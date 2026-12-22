{ self }:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.bainova-model-sync;
  sync = pkgs.callPackage ./mk-model-sync.nix { bainova = cfg.package; } {
    inherit (cfg) models directory clean;
  };
in
{
  options.services.bainova-model-sync = {
    enable = lib.mkEnableOption "scheduled Bainova model synchronization";
    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
      description = "Bainova package whose extensions offer the models; also used to install and update them.";
    };
    models = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Model IDs to track; each must be offered by an extension built into the package.";
    };
    directory = lib.mkOption {
      type = lib.types.str;
      default = "/var/lib/bainova/models";
      description = "Absolute directory shared by model sync and inference processes.";
    };
    clean = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        After a sync in which every model succeeded, run
        `bainova model clean --delete` keeping only `models`: undeclared installed
        models, and files Bainova wrote that no declared model needs, are deleted.
        Entries Bainova did not write stay.
      '';
    };
    user = lib.mkOption {
      type = lib.types.str;
      default = "bainova";
      description = "Existing service user, or bainova to create a dedicated system account.";
    };
    group = lib.mkOption {
      type = lib.types.str;
      default = "bainova";
      description = "Group that can read synchronized models.";
    };
    onCalendar = lib.mkOption {
      type = lib.types.str;
      default = "daily";
      description = "Systemd calendar expression for synchronization.";
    };
    randomizedDelaySec = lib.mkOption {
      type = lib.types.str;
      default = "30m";
      description = "Maximum random delay after the scheduled time.";
    };
  };
  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.models != [ ];
        message = "services.bainova-model-sync.models must contain at least one model ID";
      }
    ];
    users.users = lib.mkIf (cfg.user == "bainova") {
      bainova = {
        isSystemUser = true;
        group = cfg.group;
        home = "/var/lib/bainova";
      };
    };
    users.groups = lib.mkIf (cfg.group == "bainova") { bainova = { }; };
    systemd.services.bainova-model-sync = {
      description = "Synchronize declared Bainova models";
      # Only the timer starts this unit. A switch must not trigger downloads.
      restartIfChanged = false;
      stopIfChanged = false;
      wants = [ "network-online.target" ];
      after = [ "network-online.target" ];
      environment = {
        BAINOVA_MODELS_DIR = cfg.directory;
        HOME = config.users.users.${cfg.user}.home;
      };
      serviceConfig = {
        Type = "oneshot";
        User = cfg.user;
        Group = cfg.group;
        StateDirectory = "bainova";
        StateDirectoryMode = "0750";
        UMask = "0027";
        ExecStart = lib.getExe sync;
        TimeoutStartSec = "infinity";
      };
    };
    systemd.timers.bainova-model-sync = {
      wantedBy = [ "timers.target" ];
      timerConfig = {
        OnCalendar = cfg.onCalendar;
        RandomizedDelaySec = cfg.randomizedDelaySec;
        Persistent = false;
        Unit = "bainova-model-sync.service";
      };
    };
  };
}
