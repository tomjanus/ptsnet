"""Compatibility helpers for supported WNTR releases."""


def get_network_graph(wn):
    """Return a NetworkX graph using the available WNTR graph API.

    WNTR 1.5 exposes ``to_graph`` as the current method. Older versions used
    ``get_graph``; retain that fallback for compatibility with the earlier
    PTSNET environment.
    """
    to_graph = getattr(wn, "to_graph", None)
    if to_graph is not None:
        return to_graph()
    return wn.get_graph()
