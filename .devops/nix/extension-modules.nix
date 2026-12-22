# Extensions built as loadable modules for one bainova package (bainova-org/bainova#1075),
# with the same `bainova extension install` that users run, against the package's
# own SDK output.
{
  lib,
  runCommand,
  makeWrapper,
}:

rec {
  # `bainova` with its SDK: `bainova extension install` works out of the box.
  withSdk =
    bainova:
    runCommand "bainova-sdk-${bainova.version}"
      {
        nativeBuildInputs = [ makeWrapper ];
        meta.mainProgram = "bainova";
      }
      ''
        mkdir -p $out/bin
        makeWrapper ${bainova}/bin/bainova $out/bin/bainova \
          --set-default BAINOVA_SDK_DIR ${bainova.sdk}/lib/bainova/sdk
        ln -s bainova $out/bin/bainova-server
      '';

  # A read-only extension store holding `extensions`, pinned sources such as
  # non-flake inputs. Unvalidated code: review each source before adding it.
  store =
    {
      bainova,
      extensions,
    }:
    runCommand "bainova-extension-modules-${bainova.version}" { } ''
      export HOME=$TMPDIR
      export BAINOVA_SDK_DIR=${bainova.sdk}/lib/bainova/sdk
      export BAINOVA_EXTENSIONS_DIR=$out
      ${lib.concatMapStringsSep "\n" (
        extension: "${bainova}/bin/bainova extension install ${extension} --yes"
      ) extensions}
      rm -f $out/.lock
      ${bainova}/bin/bainova extension list
    '';

  # `bainova` that loads `extensions` as modules in every command.
  withExtensions =
    {
      bainova,
      extensions,
    }:
    let
      modules = store { inherit bainova extensions; };
    in
    runCommand "bainova-with-extensions-${bainova.version}"
      {
        nativeBuildInputs = [ makeWrapper ];
        passthru = { inherit modules; };
        meta.mainProgram = "bainova";
      }
      ''
        mkdir -p $out/bin
        makeWrapper ${bainova}/bin/bainova $out/bin/bainova \
          --set-default BAINOVA_EXTENSIONS_DIR ${modules}
        ln -s bainova $out/bin/bainova-server
      '';
}
