"""a user who behaves differently: more logons, more failures, more hosts, more privileges than usual."""

from .forest import ForestDetector


class UEBADetector(ForestDetector):
    name = "user behaviour"
    COLUMNS = [
        "user_logon_rate_1h", "user_failed_logon_1h", "user_unique_hosts_1h",
        "user_priv_use_1h", "user_process_diversity", "user_encoded",
    ]
