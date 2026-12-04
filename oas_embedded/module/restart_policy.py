"""Shared permission for scheduled and recovery game restarts."""
from module.exception import RequestHumanTakeover


def restart_enabled(config) -> bool:
    model = getattr(config, 'model', None)
    restart = getattr(model, 'restart', None)
    scheduler = getattr(restart, 'scheduler', None)
    return getattr(scheduler, 'enable', False) is True


def require_restart_enabled(config) -> None:
    if not restart_enabled(config):
        raise RequestHumanTakeover(
            'Restart is disabled; automatic game restart/start is blocked. '
            'Restore the game manually before continuing.')
