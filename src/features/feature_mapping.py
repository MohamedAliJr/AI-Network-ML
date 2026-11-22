
"""
Feature mapping between CIC-IDS2017 and live CICFlowMeter.

This is an initial compatibility specification.
Feature definitions must be validated before training.
"""

# Dataset column -> Live CICFlowMeter column

CANDIDATE_FEATURES = {
    # Basic flow information
    "Destination Port": "dst_port",
    "Flow Duration": "flow_duration",

    # Packet counts
    "Total Fwd Packets": "tot_fwd_pkts",
    "Total Backward Packets": "tot_bwd_pkts",

    # Packet lengths
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Total Length of Bwd Packets": "totlen_bwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean",
    "Min Packet Length": "pkt_len_min",
    "Max Packet Length": "pkt_len_max",
    "Packet Length Mean": "pkt_len_mean",

    # TCP flag counts
    "FIN Flag Count": "fin_flag_cnt",
    "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "PSH Flag Count": "psh_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "ECE Flag Count": "ece_flag_cnt",
    "CWE Flag Count": "cwr_flag_count",

    # Packet direction ratio
    "Down/Up Ratio": "down_up_ratio",

    # Traffic rates
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Fwd Packets/s": "fwd_pkts_s",
    "Bwd Packets/s": "bwd_pkts_s",

    # Flow inter-arrival times
    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Std": "flow_iat_std",
    "Flow IAT Max": "flow_iat_max",
    "Flow IAT Min": "flow_iat_min",

    # Forward inter-arrival times
    "Fwd IAT Total": "fwd_iat_tot",
    "Fwd IAT Mean": "fwd_iat_mean",
    "Fwd IAT Std": "fwd_iat_std",
    "Fwd IAT Max": "fwd_iat_max",
    "Fwd IAT Min": "fwd_iat_min",

    # Backward inter-arrival times
    "Bwd IAT Total": "bwd_iat_tot",
    "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std",
    "Bwd IAT Max": "bwd_iat_max",
    "Bwd IAT Min": "bwd_iat_min",

    # Packet-length statistics
    "Fwd Packet Length Std": "fwd_pkt_len_std",
    "Bwd Packet Length Std": "bwd_pkt_len_std",
    "Packet Length Std": "pkt_len_std",
    "Packet Length Variance": "pkt_len_var",
    "Average Packet Size": "pkt_size_avg",

    # Active period statistics
    "Active Mean": "active_mean",
    "Active Std": "active_std",
    "Active Max": "active_max",
    "Active Min": "active_min",

    # Idle period statistics
    "Idle Mean": "idle_mean",
    "Idle Std": "idle_std",
    "Idle Max": "idle_max",
    "Idle Min": "idle_min",

    # Directional TCP flags
    "Fwd PSH Flags": "fwd_psh_flags",
    "Fwd URG Flags": "fwd_urg_flags",

    # Header lengths
    "Fwd Header Length": "fwd_header_len",
    "Bwd Header Length": "bwd_header_len",
    "min_seg_size_forward": "fwd_seg_size_min",

    # Forward packets containing application data
    "act_data_pkt_fwd": "fwd_act_data_pkts",

    # Average segment sizes
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",

    # Subflow statistics
    "Subflow Fwd Packets": "subflow_fwd_pkts",
    "Subflow Bwd Packets": "subflow_bwd_pkts",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Subflow Bwd Bytes": "subflow_bwd_byts",

}


# Live values -> CIC-IDS2017 units

LIVE_CONVERSIONS = {
    # Seconds -> microseconds
    "Flow Duration": 1_000_000,

    "Flow IAT Mean": 1_000_000,
    "Flow IAT Std": 1_000_000,
    "Flow IAT Max": 1_000_000,
    "Flow IAT Min": 1_000_000,

    "Fwd IAT Total": 1_000_000,
    "Fwd IAT Mean": 1_000_000,
    "Fwd IAT Std": 1_000_000,
    "Fwd IAT Max": 1_000_000,
    "Fwd IAT Min": 1_000_000,

    "Bwd IAT Total": 1_000_000,
    "Bwd IAT Mean": 1_000_000,
    "Bwd IAT Std": 1_000_000,
    "Bwd IAT Max": 1_000_000,
    "Bwd IAT Min": 1_000_000,

    # Active/Idle: seconds -> microseconds
    "Active Mean": 1_000_000,
    "Active Std": 1_000_000,
    "Active Max": 1_000_000,
    "Active Min": 1_000_000,

    "Idle Mean": 1_000_000,
    "Idle Std": 1_000_000,
    "Idle Max": 1_000_000,
    "Idle Min": 1_000_000,

}


# Features already excluded from consideration
EXCLUDED_FEATURES = {
    # Constant features in CIC-IDS2017
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",

    # Temporarily excluded due to incompatible conventions
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
}

# Numerical features requiring additional verification

REQUIRES_VALIDATION = {
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",

    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Packets/s",
    "Bwd Packets/s",

    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",

    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",

    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",

    "Fwd Packet Length Std",
    "Bwd Packet Length Std",
    "Packet Length Std",
    "Packet Length Variance",
    "Average Packet Size",

    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",

    "Fwd PSH Flags",
    "Fwd URG Flags",

    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",

    "act_data_pkt_fwd",

    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",

    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",

}



def display_mapping():
    print("CIC-IDS2017 -> LIVE CICFlowMeter")
    print("=" * 60)

    for dataset_feature, live_feature in CANDIDATE_FEATURES.items():
        print(f"{dataset_feature} -> {live_feature}")

        factor = LIVE_CONVERSIONS.get(dataset_feature)

        if factor is not None:
            print(f"  Live conversion factor: {factor}")

        if dataset_feature in REQUIRES_VALIDATION:
            print("  Status: Requires further validation")
        else:
            print("  Status: Candidate mapping")

    print()
    print(f"Candidate mappings: {len(CANDIDATE_FEATURES)}")
    print(f"Excluded features: {len(EXCLUDED_FEATURES)}")
    print("Approved training features: Not finalized")


if __name__ == "__main__":
    display_mapping()
