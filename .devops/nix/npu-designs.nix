# The in-tree NPU designs (src/platform/npu/kernels, src/families/*/npu/kernels),
# compiled with IRON on their own (cmake/npu-designs), one derivation per
# design. Changing one kernel preserves cached outputs for the others; Bainova
# installs their combined result.
# Compilation needs no NPU; qwen3pre alone takes many minutes.
{
  lib,
  stdenv,
  cmake,
  ninja,
  iron,
  hostCxx,
  xrt,
  sourceRoot,
  runCommand,
}:

let
  # Read the canonical CMake list rather than maintaining a second design list.
  declarations = builtins.filter builtins.isList (
    builtins.split "bainova_npu_design\\(([a-z0-9_]+)" (
      builtins.readFile (sourceRoot + "/cmake/BainovaNpuDesignList.cmake")
    )
  );
  names = map builtins.head declarations;
  # The kernel directories BAINOVA_NPU_KERNELS lists; a design's sources are
  # <directory>/<name> in whichever holds it.
  kernelDirectories = map builtins.head (
    builtins.filter builtins.isList (
      builtins.split "[$][{]CMAKE_CURRENT_LIST_DIR[}]/[.][.]/(src/[a-z0-9_/]+/kernels)" (
        builtins.readFile (sourceRoot + "/cmake/BainovaNpuDesigns.cmake")
      )
    )
  );
  buildDesign =
    name:
    let
      kept = [
        "cmake/BainovaNpuDesigns.cmake"
        "cmake/BainovaNpuDesignList.cmake"
        "cmake/npu-designs"
      ]
      ++ map (directory: "${directory}/${name}") kernelDirectories;
    in
    stdenv.mkDerivation (
      {
        pname = "bainova-npu-design-${name}";
        version = "0";
        src = lib.cleanSourceWith {
          name = "bainova-npu-design-${name}-source";
          src = sourceRoot;
          filter =
            path: _type:
            let
              relativePath = lib.removePrefix "${toString sourceRoot}/" (toString path);
            in
            toString path == toString sourceRoot
            || builtins.any (
              keep:
              relativePath == keep
              || lib.hasPrefix "${keep}/" relativePath
              || lib.hasPrefix "${relativePath}/" keep
            ) kept;
        };
        cmakeDir = "../cmake/npu-designs";
        nativeBuildInputs = [
          cmake
          ninja
          xrt
        ];
        cmakeFlags = [
          "-DBAINOVA_NPU_DESIGN=${name}"
          "-DBAINOVA_NPU_HOST_CXX=${hostCxx}/bin/clang++"
          "-DBAINOVA_IRON_PYTHON=${iron}/bin/python3"
          "-DXRT_DIR=${xrt}/opt/xilinx/xrt/share/cmake/XRT"
        ];
        preConfigure = ''
          export PEANO_INSTALL_DIR=${iron.peano}
        '';
        dontFixup = true;
      }
      //
        lib.optionalAttrs
          (
            !(lib.hasInfix "if(BAINOVA_NPU_DESIGN AND" (
              builtins.readFile (sourceRoot + "/cmake/BainovaNpuDesigns.cmake")
            ))
          )
          {
            # Timing baselines may predate the per-design CMake selector.
            postPatch = ''
              substituteInPlace cmake/BainovaNpuDesigns.cmake \
                --replace-fail 'function(bainova_npu_design name)' 'function(bainova_npu_design name)
                if(BAINOVA_NPU_DESIGN AND NOT name STREQUAL BAINOVA_NPU_DESIGN)
                  return()
                endif()'
            '';
          }
    );
  designs = map buildDesign names;
in
runCommand "bainova-npu-designs" { passthru = { inherit designs; }; } (
  "mkdir -p $out/share/bainova/npu\n"
  + lib.concatMapStringsSep "\n" (design: ''
    ln -s ${design}/share/bainova/npu/* $out/share/bainova/npu/
  '') designs
)
