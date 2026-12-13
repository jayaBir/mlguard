"""Plan and apply a local Docker foundation using a dedicated Terraform state."""

import argparse
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "infra/terraform/environments/local"
ROLES = ("tracking", "governance", "training", "drift")
ENVIRONMENT = re.compile(r"[a-z](?:[a-z0-9-]{0,22}[a-z0-9])?")
LOCAL_ENDPOINT = re.compile(
    r"npipe:////\./pipe/(?:docker_engine|dockerDesktopLinuxEngine)"
    r"|unix:///[a-zA-Z0-9_./-]+\.sock"
)
TOOL_IMAGE = re.compile(r"hashicorp/terraform@sha256:[0-9a-f]{64}")
TOOL_SOCKET = "unix:///var/run/docker.sock"


def run(args, *, codes=(0,), capture=True, env=None):
    result = subprocess.run(
        [str(arg) for arg in args],
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE if capture else None,
        timeout=360,
        check=False,
    )
    if result.returncode not in codes:
        if capture and result.stdout:
            print(result.stdout, file=sys.stderr)
        raise RuntimeError(f"{Path(args[0]).name} {args[1]} exited {result.returncode}")
    return result


def resource_names(environment, monitoring):
    if not ENVIRONMENT.fullmatch(environment):
        raise ValueError("Invalid environment identifier")
    prefix = f"mlguard-tf-{environment}"
    return {
        "network": prefix,
        **{
            role: f"{prefix}-{role}"
            for role in (*ROLES, *(("metrics",) if monitoring else ()))
        },
    }


def resources(doc):
    """Read managed resources from a flattened Terraform show document."""
    if not doc:
        return {}
    root = doc.get("root_module", {})
    modules = [root, *root.get("child_modules", [])]
    return {
        r["address"]: r["values"]
        for module in modules
        for r in module.get("resources", [])
    }


def expected_addresses(names):
    return {
        "module.foundation.docker_network.local": "network",
        **{
            f'module.foundation.docker_volume.storage["{role}"]': role
            for role in names
            if role != "network"
        },
    }


def check_plan(plan, names, config, state, *, destroy=False):
    expected = expected_addresses(names)
    inputs = {k: entry["value"] for k, entry in plan.get("variables", {}).items()}
    if inputs != config or plan.get("errored") or plan.get("complete") is False:
        raise ValueError(
            "Plan inputs or completeness differ from the initialized environment"
        )
    seen = set()
    for change in plan.get("resource_changes", []):
        address = change["address"]
        if (
            address not in expected
            or address in seen
            or change.get("mode") != "managed"
        ):
            raise ValueError("Plan contains an unexpected resource")
        seen.add(address)
        role = expected[address]
        detail = change["change"]
        actions = detail["actions"]
        allowed = (["delete"],) if destroy else (["create"], ["no-op"])
        if (
            actions not in allowed
            or change.get("previous_address")
            or detail.get("importing")
        ):
            raise ValueError(f"Unexpected action on {address}: {actions}")
        value = detail["before" if destroy else "after"]
        if value["name"] != names[role]:
            raise ValueError("Plan resource name differs from the environment")
        if actions in (["no-op"], ["delete"]) and (
            address not in state or detail["before"]["id"] != state[address]["id"]
        ):
            raise ValueError("Plan references a resource outside the current state")
    if seen != set(expected):
        raise ValueError("Plan does not cover the complete expected inventory")


def compose_values(outputs, names, live, environment):
    if set(outputs) != {"environment", "network", "volumes"}:
        raise ValueError("Unexpected Terraform outputs")
    volumes = {role: name for role, name in names.items() if role != "network"}
    if (
        outputs["environment"]["value"] != environment
        or outputs["network"]["value"]
        != {"name": names["network"], "id": live["network"]}
        or outputs["volumes"]["value"] != volumes
        or set(live) != set(names)
    ):
        raise ValueError("Terraform outputs differ from verified Docker resources")
    return {"MLGUARD_TF_" + role.upper(): name for role, name in names.items()}


def local_docker():
    if any(os.environ.get(key) for key in ("DOCKER_HOST", "DOCKER_CONTEXT")):
        raise ValueError(
            "Select the local Docker context explicitly with docker context use"
        )
    context = run(["docker", "context", "show"]).stdout.strip()
    data = json.loads(run(["docker", "context", "inspect", context]).stdout)[0]
    endpoint = data["Endpoints"]["docker"]["Host"]
    if not LOCAL_ENDPOINT.fullmatch(endpoint):
        raise ValueError(
            "Docker context must use an approved local socket or named pipe"
        )
    engine = json.loads(
        run(["docker", "--host", endpoint, "info", "--format", "{{json .}}"]).stdout
    )
    if engine["OSType"] != "linux" or not engine.get("ID"):
        raise ValueError("A local Linux Docker engine with a stable ID is required")
    return {"context": context, "endpoint": endpoint, "engine_id": engine["ID"]}


class Foundation:
    def __init__(self, environment, terraform, terraform_image=None):
        self.environment = environment
        resource_names(environment, False)
        self.directory = ROOT / ".mlguard/terraform" / environment
        self.metadata_file = self.directory / "environment.json"
        self.state_file = self.directory / "terraform.tfstate"
        self.vars_file = self.directory / "inputs.tfvars.json"
        self.plan_file = self.directory / "review.tfplan"
        self.terraform = terraform
        if terraform_image and not TOOL_IMAGE.fullmatch(terraform_image):
            raise ValueError(
                "Use a digest-pinned official hashicorp/terraform tool image"
            )
        self.terraform_image = terraform_image
        self.env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("TF_CLI_ARGS", "TF_VAR_")) and k != "TF_WORKSPACE"
        }
        self.env.update(
            TF_DATA_DIR=str(self.directory / ".terraform"), TF_IN_AUTOMATION="1"
        )

    @contextmanager
    def locked(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        lock = self.directory / "operation.lock"
        lock.mkdir()
        try:
            yield
        finally:
            lock.rmdir()

    def tf(self, *args, **kwargs):
        if self.terraform_image:
            translated = [
                str(arg).replace(str(self.directory) + os.sep, "/workspace/state/")
                for arg in args
            ]
            return run(
                [
                    "docker",
                    "--host",
                    self.connection["endpoint"],
                    "run",
                    "--rm",
                    "--pull=never",
                    "--mount",
                    f"type=bind,source={CONFIG.parents[1]},target=/workspace/config,readonly",
                    "--mount",
                    f"type=bind,source={self.directory},target=/workspace/state",
                    "--mount",
                    "type=bind,source=/var/run/docker.sock,target=/var/run/docker.sock",
                    "--env",
                    "TF_DATA_DIR=/workspace/state/.terraform",
                    "--env",
                    "TF_IN_AUTOMATION=1",
                    self.terraform_image,
                    "-chdir=/workspace/config/environments/local",
                    *translated,
                ],
                **kwargs,
            )
        return run([self.terraform, f"-chdir={CONFIG}", *args], env=self.env, **kwargs)

    def init(self, monitoring, disposable):
        if (
            self.metadata_file.exists()
            or self.state_file.exists()
            or self.vars_file.exists()
        ):
            raise ValueError("Environment already initialized or partially initialized")
        self.connection = local_docker()
        metadata = {
            "docker": self.connection,
            "terraform_image": self.terraform_image,
            "disposable": disposable,
            "variables": {
                "environment": self.environment,
                "monitoring": monitoring,
                "foundation_id": uuid4().hex,
                "docker_host": TOOL_SOCKET
                if self.terraform_image
                else self.connection["endpoint"],
            },
        }
        self.tf(
            "init",
            "-input=false",
            "-lockfile=readonly",
            f"-backend-config=path={self.state_file}",
            capture=False,
        )
        self.tf("validate", capture=False)
        self.vars_file.write_text(json.dumps(metadata["variables"]), encoding="utf-8")
        self.metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def load(self):
        self.metadata = json.loads(self.metadata_file.read_text(encoding="utf-8"))
        self.config = self.metadata["variables"]
        self.connection = local_docker()
        if (
            self.config["environment"] != self.environment
            or json.loads(self.vars_file.read_text(encoding="utf-8")) != self.config
            or self.metadata["docker"] != self.connection
            or self.metadata.get("terraform_image") != self.terraform_image
            or type(self.metadata["disposable"]) is not bool
            or type(self.config["monitoring"]) is not bool
            or self.config["docker_host"]
            != (TOOL_SOCKET if self.terraform_image else self.connection["endpoint"])
        ):
            raise ValueError("Environment inputs or local Docker identity changed")
        self.names = resource_names(self.environment, self.config["monitoring"])

    def docker(self, *args):
        return run(["docker", "--host", self.connection["endpoint"], *args]).stdout

    def state(self):
        return resources(json.loads(self.tf("show", "-json").stdout).get("values"))

    def inventory(self, state, *, destroy=False, complete=False):
        expected = expected_addresses(self.names)
        if not set(state) <= set(expected):
            raise ValueError("State contains unexpected resources")
        live = {}
        listed = {
            kind: self.docker(kind, "ls", "--format", "{{.Name}}").splitlines()
            for kind in ("network", "volume")
        }
        for address, role in expected.items():
            kind = "network" if role == "network" else "volume"
            name = self.names[role]
            count = listed[kind].count(name)
            if count > 1:
                raise ValueError(f"Duplicate Docker resource name {name}")
            if not count:
                if complete:
                    raise ValueError(f"Missing Docker resource {name}")
                continue
            item = json.loads(self.docker(kind, "inspect", name))[0]
            identifier = item["Id"] if kind == "network" else item["Name"]
            labels = {
                "org.mlguard.application": "MLGuard",
                "org.mlguard.managed-by": "Terraform",
                "org.mlguard.environment": self.environment,
                "org.mlguard.purpose": role,
                "org.mlguard.foundation": self.config["foundation_id"],
            }
            if (
                address not in state
                or state[address]["id"] != identifier
                or item["Name"] != name
                or any(
                    (item.get("Labels") or {}).get(k) != v for k, v in labels.items()
                )
            ):
                raise ValueError(f"Docker name collision or ownership mismatch: {name}")
            if (
                destroy
                and self.docker("ps", "-aq", "--filter", f"{kind}={name}").strip()
            ):
                raise ValueError(
                    f"Refusing teardown of {name} with attached containers"
                )
            live[role] = identifier
        return live

    def plan(self, destroy):
        self.load()
        if destroy and not self.metadata["disposable"]:
            raise ValueError(
                "Destroy is reserved for disposable infrastructure-only environments"
            )
        state = self.state()
        self.inventory(state, destroy=destroy, complete=destroy)
        args = ["-destroy"] if destroy else []
        self.plan_file.unlink(missing_ok=True)
        result = self.tf(
            "plan",
            *args,
            "-input=false",
            "-lock-timeout=30s",
            "-detailed-exitcode",
            f"-var-file={self.vars_file}",
            f"-out={self.plan_file}",
            capture=False,
            codes=(0, 2),
        )
        self.verify_plan(state, destroy)
        return result.returncode

    def verify_plan(self, state, destroy):
        document = json.loads(self.tf("show", "-json", self.plan_file).stdout)
        check_plan(document, self.names, self.config, state, destroy=destroy)

    def apply(self, destroy):
        self.load()
        if destroy and not self.metadata["disposable"]:
            raise ValueError(
                "Destroy is reserved for disposable infrastructure-only environments"
            )
        state = self.state()
        self.inventory(state, destroy=destroy, complete=destroy)
        self.verify_plan(state, destroy)
        self.tf(
            "apply", "-input=false", "-lock-timeout=30s", self.plan_file, capture=False
        )
        live = self.inventory(self.state(), complete=not destroy)
        if destroy and (live or self.state()):
            raise ValueError("Destroy left managed resources")
        print(json.dumps(live, sort_keys=True))
        return live

    def export(self):
        self.load()
        if self.metadata["disposable"]:
            raise ValueError(
                "Disposable infrastructure-only environments cannot be exported"
            )
        live = self.inventory(self.state(), complete=True)
        outputs = json.loads(self.tf("output", "-json").stdout)
        values = compose_values(outputs, self.names, live, self.environment)
        path = self.directory / "compose.env"
        path.write_text(
            "".join(f"{key}={value}\n" for key, value in values.items()),
            encoding="utf-8",
        )
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument("--terraform", default="terraform")
    runtime.add_argument("--terraform-image")
    parser.add_argument("environment")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--monitoring", action="store_true")
    init.add_argument("--disposable", action="store_true")
    plan = commands.add_parser("plan")
    plan.add_argument("--destroy", action="store_true")
    apply = commands.add_parser("apply")
    apply.add_argument("--approve", action="store_true", required=True)
    apply.add_argument("--destroy", action="store_true")
    commands.add_parser("export")
    args = parser.parse_args()
    try:
        foundation = Foundation(args.environment, args.terraform, args.terraform_image)
        with foundation.locked():
            if args.command == "init":
                foundation.init(args.monitoring, args.disposable)
            elif args.command == "plan":
                return foundation.plan(args.destroy)
            elif args.command == "apply":
                foundation.apply(args.destroy)
            else:
                foundation.export()
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Provisioning stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
