{
  lib,
  writeShellApplication,
  python3,
  util-linux,
  coreutils,
  bainova,
}:
{
  models,
  directory ? "/var/lib/bainova/models",
  clean ? false,
}:
let
  # Only models the package itself ships can be synchronized: the service never
  # installs extensions, so a registry-only model would fail on every run.
  known = map (model: model.id) (
    bainova.extensionMetadata.models
      or (throw "bainova model sync: the Bainova package exposes no extensionMetadata; build it with extensions instead of wrapping it")
  );
  unknown = lib.subtractLists known models;
  specification = builtins.toJSON (lib.unique models);
in
assert lib.assertMsg (lib.all builtins.isString models) "bainova model sync: models must be strings";
assert lib.assertMsg (
  unknown == [ ]
) "bainova model sync: the Bainova package offers no models ${lib.concatStringsSep ", " unknown}; it offers ${lib.concatStringsSep ", " known}";
assert lib.assertMsg (lib.hasPrefix "/" directory) "bainova model sync: directory must be absolute";
assert lib.assertMsg (builtins.isBool clean) "bainova model sync: clean must be a boolean";
# Without a model to keep, clean would keep every installed one.
assert lib.assertMsg (
  !clean || models != [ ]
) "bainova model sync: clean needs at least one model to keep";
writeShellApplication {
  name = "bainova-model-sync";
  runtimeInputs = [
    python3
    util-linux
    coreutils
  ];
  text = ''
    export BAINOVA_MODELS_DIR=${lib.escapeShellArg directory}
    mkdir -p "$BAINOVA_MODELS_DIR"
    exec 9>"$BAINOVA_MODELS_DIR/.sync.lock"
    flock 9
    python3 ${./model-sync.py} ${lib.escapeShellArg "${bainova}/bin/bainova"} ${lib.escapeShellArg specification}${lib.optionalString clean " clean"}
  '';
}
