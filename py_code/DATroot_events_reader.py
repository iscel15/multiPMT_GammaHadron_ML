import uproot
import pandas as pd
import numpy as np
from py_code import DATroot_primary_reader as dat
import os
import pyarrow as pa, pyarrow.parquet as pq, gc
from py_code import reco_regression

# ============================================================
# ADDED: shower reconstruction
# ============================================================
from multiPMT_reco.multiPMT_reco import core_reco, direction_reco


def Read_Roots_For_Training(
    DATname: str,
    path_to_DAT_root: str,
    fit_type: str,
    output_dir_smu: str,
    output_dir_nmu: str,
    max_time: float,
    max_energy: float,
    max_theta: float,
    min_energy: float = 100 * (10**3),
    min_theta: float = 0,
    verbose: bool = False
):

    if not os.path.exists(path_to_DAT_root):
        return pd.DataFrame(), pd.DataFrame()

    else:
        if verbose:
            print("Working on ", path_to_DAT_root)

    with uproot.open(path_to_DAT_root) as DAT:

        if "XCDF" in DAT:
            tree = DAT["XCDF"]

        else:
            if verbose:
                print(f"Skipping {path_to_DAT_root}: 'XCDF' not found")

            return pd.DataFrame()

    # DAT = uproot.open(path_to_DAT_root)
    # tree = DAT["XCDF"]

    df = tree.arrays(library="pd")

    evts_number = len(df["HAWCSim.Evt.Num"].unique())
    selected_prims = 0

    for i in df["HAWCSim.Evt.Num"].unique():

        p = df[df["HAWCSim.Evt.Num"] == i]

        p_theta = np.asarray(
            p["HAWCSim.Evt.Theta"].iloc[0]
        )

        p_energy = np.asarray(
            p["HAWCSim.Evt.Energy"].iloc[0]
        )

        p_X = np.asarray(
            p["HAWCSim.Evt.X"].iloc[0]
        )

        p_Y = np.asarray(
            p["HAWCSim.Evt.Y"].iloc[0]
        )

        p_R = np.sqrt(
            p_X**2 + p_Y**2
        )

        # ====================================================
        # Existing reconstructed energy
        # ====================================================

        PE_True = np.asarray(
            p["HAWCSim.Evt.nPE"].iloc[0]
        )

        E_reco = (
            reco_regression.E_reco(
                PE_True,
                fit_type
            )
            * 1000
        )  # GeV

        # ====================================================

        # Original cut based on nominal energy:
        #
        # if (
        #     (p_theta > max_theta)
        #     or (p_energy > max_energy)
        #     or (p_theta < min_theta)
        #     or (p_energy < min_energy)
        # ):
        #     continue

        # Current cut based on reconstructed energy

        if (
            (p_theta > max_theta)
            or (E_reco > max_energy)
            or (p_theta < min_theta)
            or (E_reco < min_energy)
        ):
            continue

        else:

            # print("E_reco [TeV] = ", E_reco / 1000)

            # Add station positions to each PE

            p = dat.get_stations_info(
                p,
                "../survey_and_array_txt_repo/tank_pos_H_4FF.txt"
            )

            if p is None:
                continue

            # ============================================================
            # ADDED: shower reconstruction
            #
            # The reconstruction must be performed here:
            #
            # 1. Station coordinates are already available.
            # 2. Raw HAWCSim PE times are still available.
            # 3. The shower-plane time correction has NOT been applied yet.
            # ============================================================

            pe_x = np.asarray(
                p["PE.Station_X"].iloc[0],
                dtype=float
            )

            pe_y = np.asarray(
                p["PE.Station_Y"].iloc[0],
                dtype=float
            )

            pe_times = np.asarray(
                p["HAWCSim.PE.Time"].iloc[0],
                dtype=float
            )

            # Reconstruct shower core

            x_reco, y_reco = core_reco(
                pe_x,
                pe_y
            )

            # Reconstruct shower direction from raw PE times

            theta_reco, phi_reco = direction_reco(
                pe_x,
                pe_y,
                pe_times,
                x_reco,
                y_reco
            )

            # Store event-level reconstructed quantities.
            #
            # Energy is kept in GeV.
            # Core coordinates remain in the coordinate units used
            # by the reconstruction input.
            # Theta and phi are converted from radians to degrees.

            p["Reco_Energy"] = E_reco
            p["Reco_XCore"] = x_reco
            p["Reco_YCore"] = y_reco
            p["Reco_Theta"] = np.degrees(theta_reco)
            p["Reco_Phi"] = np.degrees(phi_reco)

            # ============================================================
            # END ADDED: shower reconstruction
            # ============================================================

            # Determine event trigger time

            p = dat.get_shower_time(p)

            check_trigger_time = p["Trigger_Time"].iloc[0]

            if np.isnan(check_trigger_time.any()):
                continue

            selected_prims += 1

            # Apply shower-plane time correction

            p = dat.get_dt_correction(p)
            p = dat.appy_time_correction(p)

            # Build station-level training dataframes

            p_sm = dat.get_st_lvl_train_sm_df(
                p,
                max_time=max_time
            )

            p_nmu = dat.get_st_lvl_train_nmu_df(
                p,
                max_time=max_time
            )

            output_dir_smu = output_dir_smu
            output_dir_nmu = output_dir_nmu

            # Save single-muon stations

            out_path_smu = (
                f"{output_dir_smu}{DATname}_{i}.parquet"
            )

            table_smu = pa.Table.from_pandas(
                p_sm
            )

            pq.write_table(
                table_smu,
                out_path_smu,
                compression="zstd"
            )

            # Save background stations

            out_path_nmu = (
                f"{output_dir_nmu}{DATname}_{i}.parquet"
            )

            table_nmu = pa.Table.from_pandas(
                p_nmu
            )

            pq.write_table(
                table_nmu,
                out_path_nmu,
                compression="zstd"
            )

    print(
        DATname,
        ", Number of primaries in this DAT ",
        evts_number,
        "-> Primaries after the cut = ",
        selected_prims
    )

    if selected_prims != 0:
        return p_sm, p_nmu

    else:
        empty_df = pd.DataFrame()
        return empty_df, empty_df


def Read_Roots_For_Testing(
    output_dir: str,
    DATname: str,
    path_to_DAT_root: str,
    fit_type: str,
    max_time: float,
    max_energy: float,
    max_theta: float,
    min_energy: float = 100 * (10**3),
    min_theta: float = 0,
    verbose: bool = False
):

    if not os.path.exists(path_to_DAT_root):
        return pd.DataFrame(), pd.DataFrame()

    else:
        if verbose:
            print("Working on ", path_to_DAT_root)

    try:

        with uproot.open(path_to_DAT_root) as DAT:

            if "XCDF" not in DAT:
                print(
                    f"Skipping {path_to_DAT_root}: no XCDF"
                )

                return pd.DataFrame()

            tree = DAT["XCDF"]

    except Exception as e:

        print(
            f"Skipping {path_to_DAT_root}: {e}"
        )

        return pd.DataFrame()

    # DAT = uproot.open(path_to_DAT_root)
    # tree = DAT["XCDF"]

    df = tree.arrays(
        library="pd"
    )

    evts_number = len(
        df["HAWCSim.Evt.Num"].unique()
    )

    selected_prims = 0

    for i in df["HAWCSim.Evt.Num"].unique():

        p = df[
            df["HAWCSim.Evt.Num"] == i
        ]

        p_theta = np.asarray(
            p["HAWCSim.Evt.Theta"].iloc[0]
        )

        p_energy = np.asarray(
            p["HAWCSim.Evt.Energy"].iloc[0]
        )

        p_X = np.asarray(
            p["HAWCSim.Evt.X"].iloc[0]
        )

        p_Y = np.asarray(
            p["HAWCSim.Evt.Y"].iloc[0]
        )

        p_R = np.sqrt(
            p_X**2 + p_Y**2
        )

        # ====================================================
        # Existing reconstructed energy
        # ====================================================

        PE_True = np.asarray(
            p["HAWCSim.Evt.nPE"].iloc[0]
        )

        E_reco = (
            reco_regression.E_reco(
                PE_True,
                fit_type
            )
            * 1000
        )  # GeV

        # ====================================================

        if (
            (p_theta > max_theta)
            or (E_reco > max_energy)
            or (p_theta < min_theta)
            or (E_reco < min_energy)
        ):
            continue

        else:

            # print("E_reco [TeV] = ", E_reco / 1000)

            # Add station positions to each PE

            p = dat.get_stations_info(
                p,
                "../survey_and_array_txt_repo/tank_pos_H_4FF.txt"
            )

            if p is None:
                continue

            # ============================================================
            # ADDED: shower reconstruction
            #
            # The reconstruction is performed before the shower-plane
            # time correction so that direction_reco receives the
            # original HAWCSim PE arrival times.
            # ============================================================

            pe_x = np.asarray(
                p["PE.Station_X"].iloc[0],
                dtype=float
            )

            pe_y = np.asarray(
                p["PE.Station_Y"].iloc[0],
                dtype=float
            )

            pe_times = np.asarray(
                p["HAWCSim.PE.Time"].iloc[0],
                dtype=float
            )

            # Reconstruct shower core

            x_reco, y_reco = core_reco(
                pe_x,
                pe_y
            )

            # Reconstruct shower direction from raw PE times

            theta_reco, phi_reco = direction_reco(
                pe_x,
                pe_y,
                pe_times,
                x_reco,
                y_reco
            )

            # Store event-level reconstructed quantities

            p["Reco_Energy"] = E_reco
            p["Reco_XCore"] = x_reco
            p["Reco_YCore"] = y_reco
            p["Reco_Theta"] = np.degrees(theta_reco)
            p["Reco_Phi"] = np.degrees(phi_reco)

            # ============================================================
            # END ADDED: shower reconstruction
            # ============================================================

            # Determine event trigger time

            p = dat.get_shower_time(p)

            check_trigger_time = p[
                "Trigger_Time"
            ].iloc[0]

            if np.isnan(
                check_trigger_time.any()
            ):
                continue

            # Apply shower-plane time correction

            p = dat.get_dt_correction(p)
            p = dat.appy_time_correction(p)

            selected_prims += 1

            # Build station-level test dataframe

            p_test = dat.get_st_lvl_test_df(
                p,
                max_time=max_time
            )

            # Save test event

            out_path = (
                f"{output_dir}{DATname}_{i}.parquet"
            )

            table = pa.Table.from_pandas(
                p_test
            )

            pq.write_table(
                table,
                out_path,
                compression="zstd"
            )

    if selected_prims == 0:

        print(
            "Sorry, no primaries after the cut :("
        )

        return pd.DataFrame()

    else:

        print(
            DATname,
            ", Number of primaries in this DAT ",
            evts_number,
            "-> Primaries after the cut = ",
            selected_prims
        )

        return p_test