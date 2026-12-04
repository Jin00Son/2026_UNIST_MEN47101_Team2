"""Use the local IndyDCP SDK or the installation in the enclosing project."""

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
