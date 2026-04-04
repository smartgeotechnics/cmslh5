"""
setup.py — post-install PATH fix for cmslh5.

This hook runs during `pip install` from source (sdist) or `pip install -e .`.
It does NOT run when installing a pre-built wheel from PyPI; in that case the
PATH fix is applied on first invocation of cmslh5-convert instead.
"""

from setuptools import setup
from setuptools.command.install import install
from setuptools.command.develop import develop


def _fix_path():
    try:
        from cmslh5._path_setup import ensure_scripts_on_path
        ensure_scripts_on_path()
    except Exception:
        pass


class PostInstall(install):
    def run(self):
        super().run()
        _fix_path()


class PostDevelop(develop):
    def run(self):
        super().run()
        _fix_path()


setup(cmdclass={'install': PostInstall, 'develop': PostDevelop})
