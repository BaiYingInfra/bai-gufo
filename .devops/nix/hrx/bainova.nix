# Experimental: Bainova running on the HRX HIP runtime. The Bainova binaries are
# unchanged; the wrappers put HRX's drop-in libamdhip64.so.7 first on the
# library path.
{
  lib,
  runCommand,
  makeWrapper,
  bainova,
  hrx,
}:

runCommand "bainova-hrx-${bainova.version}"
  {
    nativeBuildInputs = [ makeWrapper ];
    passthru = { inherit bainova hrx; };
    meta = bainova.meta // {
      description = "Bainova on the HRX HIP runtime (experimental)";
    };
  }
  ''
    mkdir -p $out/bin
    for program in bainova bainova-server; do
      makeWrapper ${bainova}/bin/$program $out/bin/$program \
        --prefix LD_LIBRARY_PATH : ${hrx}/lib
    done
    ln -s ${hrx}/bin/hrx-info ${hrx}/bin/iree-profile $out/bin/
  ''
