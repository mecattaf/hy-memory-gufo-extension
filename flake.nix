{
  description = "Original BF16 Tencent Hy-Memory 30B-A3B for Gufo";
  inputs.gufo.url = "github:gufo-org/gufo/ca42c1761cc900cd823961e58d9c02ee9bf86133";
  inputs.nixpkgs.follows = "gufo/nixpkgs";
  outputs = { self, gufo, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      engine = gufo.packages.${system}.release;
      cargoDeps = pkgs.rustPlatform.importCargoLock {
        lockFile = ./src/hymemory/tokenizer-rs/Cargo.lock;
      };
      moduleJobPools = pkgs.writeText "hymemory-module-job-pools.cmake" ''
        # Scheduling only; the pinned Gufo SDK selects compilers and flags.
        set(CMAKE_JOB_POOLS "hymemory_compile=2;hymemory_link=1" CACHE STRING "Bound Hy-Memory module build jobs" FORCE)
        set(CMAKE_JOB_POOL_COMPILE "hymemory_compile" CACHE STRING "" FORCE)
        set(CMAKE_JOB_POOL_LINK "hymemory_link" CACHE STRING "" FORCE)
      '';
      modules = pkgs.runCommand "gufo-hymemory-modules-0.1.2" {
        # These native scheduling controls apply only to this Nix module build.
        CMAKE_TOOLCHAIN_FILE = moduleJobPools;
        CARGO_BUILD_JOBS = "2";
      } ''
        export CARGO_HOME="$TMPDIR/cargo-home"
        mkdir -p "$CARGO_HOME"
        cat > "$CARGO_HOME/config.toml" <<CARGO_CONFIG
        [source.crates-io]
        replace-with = "vendored-sources"
        [source.vendored-sources]
        directory = "${cargoDeps}"
        [net]
        offline = true
        CARGO_CONFIG
        export GUFO_SDK_DIR=${engine.sdk}/lib/gufo/sdk
        export GUFO_EXTENSIONS_DIR=$out
        ${engine}/bin/gufo extension install ${self} --yes
        rm -f "$out/.lock"
        ${engine}/bin/gufo diagnose --section extensions
      '';
      package = pkgs.runCommand "gufo-hymemory-0.39.0" {
        nativeBuildInputs = [ pkgs.makeWrapper ];
        passthru = { inherit engine modules cargoDeps; };
        meta.mainProgram = "gufo";
      } ''
        mkdir -p "$out/bin"
        makeWrapper ${engine}/bin/gufo "$out/bin/gufo" \
          --set-default GUFO_EXTENSIONS_DIR ${modules}
      '';
    in {
      packages.${system} = {
        default = package;
        inherit modules;
        cargo-deps = cargoDeps;
      };
      devShells.${system}.default = gufo.devShells.${system}.default;
    };
}
