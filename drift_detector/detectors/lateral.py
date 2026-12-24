"""
someone moving from host to host. logins are seen as a graph: how many hosts one account reaches, how
many accounts reach one host, and whether this account was ever seen on this host.
"""

from .forest import ForestDetector


class LateralMovementDetector(ForestDetector):
    name = "lateral movement"
    COLUMNS = [
        "src_out_degree_1h", "dst_in_degree_1h", "edge_frequency_1h",
        "is_new_edge", "is_privileged_logon", "hop_count",
    ]
