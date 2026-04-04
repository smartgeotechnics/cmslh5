"""
PATH self-repair for cmslh5 CLI tools.

When pip installs a package with --user, scripts land in ~/.local/bin which
is often absent from PATH on Linux.  Call ensure_scripts_on_path() once at
CLI entry to detect and silently fix this for future shell sessions.
"""

import os
import sys
from pathlib import Path


def _scripts_dir() -> Path:
    """Return the directory that contains the currently-running script."""
    return Path(sys.executable).parent


def _shell_configs() -> list:
    """Return shell config files that exist (or should be created)."""
    home = Path.home()
    shell = os.environ.get('SHELL', '')
    candidates = []
    if 'zsh' in shell:
        candidates = [home / '.zshrc', home / '.zprofile']
    else:
        candidates = [home / '.bashrc', home / '.bash_profile']
    # Always include .profile as a fallback
    candidates.append(home / '.profile')
    return candidates


def ensure_scripts_on_path() -> bool:
    """
    Check if the scripts directory is on PATH.  If not, append it to every
    existing shell config file and print a one-time notice.

    Returns True if a fix was applied, False if PATH was already correct.
    """
    scripts_dir = _scripts_dir()
    path_dirs = [Path(p) for p in os.environ.get('PATH', '').split(os.pathsep)]

    if scripts_dir in path_dirs:
        return False  # Already on PATH — nothing to do

    line = f'\nexport PATH="{scripts_dir}:$PATH"  # added by cmslh5\n'
    fixed = []

    for cfg in _shell_configs():
        try:
            # Skip if the entry is already present
            if cfg.exists() and str(scripts_dir) in cfg.read_text():
                continue
            with cfg.open('a') as f:
                f.write(line)
            fixed.append(str(cfg))
        except OSError:
            pass

    if fixed:
        print(
            f"\n[cmslh5] Added {scripts_dir} to PATH in: {', '.join(fixed)}\n"
            f"[cmslh5] Restart your terminal (or run: export PATH=\"{scripts_dir}:$PATH\")\n",
            file=sys.stderr,
        )
        return True

    return False
