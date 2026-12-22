# Evaluate real NixOS service units with the actual default/release packages.
# This checks module integration without realizing either GPU closure.
{
  pkgs,
  defaultPackage,
  releasePackage,
}:
let
  inherit (pkgs) lib;
  evaluate =
    package:
    let
      command =
        import ./mk-serve.nix
          {
            inherit lib;
            bainova = package;
          }
          {
            model = "/var/lib/bainova/model.gguf";
            provider = "flash-next-q4";
            speculative = "mtp";
            mtpModel = "/var/lib/bainova/draft.gguf";
            port = 8080;
          };
      os = import (pkgs.path + "/nixos/lib/eval-config.nix") {
        inherit pkgs;
        system = pkgs.stdenv.hostPlatform.system;
        modules = [
          {
            boot.isContainer = true;
            system.stateVersion = "26.05";
            systemd.services.bainova = {
              wantedBy = [ "multi-user.target" ];
              serviceConfig = {
                ExecStart = command;
                User = "bainova";
                Restart = "on-failure";
              };
            };
            users.users.bainova = {
              isSystemUser = true;
              group = "bainova";
            };
            users.groups.bainova = { };
          }
        ];
      };
      unit = os.config.systemd.services.bainova;
    in
    unit.serviceConfig.ExecStart == command
    && lib.hasPrefix "${package}/bin/bainova serve --port 8080 llm" command
    && lib.hasInfix "--mtp-model /var/lib/bainova/draft.gguf" command
    && unit.serviceConfig.User == "bainova"
    && builtins.elem "multi-user.target" unit.wantedBy;
in
assert lib.assertMsg (evaluate defaultPackage) "default mkServe NixOS unit evaluation failed";
assert lib.assertMsg (evaluate releasePackage) "release mkServe NixOS unit evaluation failed";
assert lib.assertMsg (
  !defaultPackage.extensionsFromLock && releasePackage.extensionsFromLock
) "default/release extension selection changed";
assert lib.assertMsg (
  defaultPackage.extensionMetadata.selectionMode == "discovery"
  && releasePackage.extensionMetadata.selectionMode == "lock"
) "serving metadata selection changed";
assert lib.assertMsg (
  defaultPackage.releaseVersion == null && releasePackage.releaseVersion != null
) "default/release version policy changed";
true
