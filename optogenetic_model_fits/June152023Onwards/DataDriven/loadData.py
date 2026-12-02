import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root, fixed_point
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import savgol_filter

def load_data():

    # Load Training Data
    filename = "/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_TimeCourse_Jun9_23.xlsx"
    df_br1 = pd.read_excel(filename, sheet_name="Bioreactor1")
    df_br2 = pd.read_excel(filename, sheet_name="Bioreactor2")

    # Truncate data to remove initial lag phase
    time_cutoff = 18
    df_br1_trunc = df_br1[df_br1["BatchTime"] > time_cutoff].copy()
    df_br2_trunc = df_br2[df_br2["BatchTime"] > time_cutoff].copy()

    df_br1_trunc["BatchTime"] = df_br1_trunc["BatchTime"] - df_br1_trunc["BatchTime"].iloc[0]
    df_br2_trunc["BatchTime"] = df_br2_trunc["BatchTime"] - df_br2_trunc["BatchTime"].iloc[0]

    # Smooth data using Savitzky-Golay filter
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html
    # Parameters
    window_size = 151
    poly_order = 3
    deriv = 0
    df_br1_trunc["GrowthRateSmooth"] = savgol_filter(df_br1_trunc["GrowthRate"], window_size, poly_order, deriv=deriv)
    df_br2_trunc["GrowthRateSmooth"] = savgol_filter(df_br2_trunc["GrowthRate"], window_size, poly_order, deriv=deriv)

    time_arr_multisetpoint = np.arange(0, df_br1_trunc["BatchTime"].iloc[-1], 0.5)
    mu_arr_multisetpoint = np.interp(time_arr_multisetpoint, df_br1_trunc["BatchTime"], df_br1_trunc["GrowthRateSmooth"])
    pulse_arr_multisetpoint = np.interp(time_arr_multisetpoint, df_br1_trunc["BatchTime"], df_br1_trunc["Phase"])

    # Split dataframe by Phase

    df_br1_trunc_grouped = df_br1_trunc.groupby("Phase")
    df_br2_trunc_grouped = df_br2_trunc.groupby("Phase")

    keys = list(df_br1_trunc_grouped.groups.keys())

    mu_mean_br1 = []
    mu_std_br1 = []
    mu_mean_br2 = []
    mu_std_br2 = []
    mu_mean_overall = []
    mu_std_overall = []

    rangeme = 20

    for key in keys:
        df = df_br1_trunc_grouped.get_group(key)
        mu_mean_br1.append(df["GrowthRateSmooth"].iloc[-rangeme:].mean())
        mu_std_br1.append(df["GrowthRateSmooth"].iloc[-rangeme:].std())
        df = df_br2_trunc_grouped.get_group(key)
        mu_mean_br2.append(df["GrowthRateSmooth"].iloc[-rangeme:].mean())
        mu_std_br2.append(df["GrowthRateSmooth"].iloc[-rangeme:].std())

        mu_mean_overall.append((mu_mean_br1[-1] + mu_mean_br2[-1])/2)
        mu_std_overall.append(np.sqrt(mu_std_br1[-1]**2 + mu_std_br2[-1]**2))
        
    # Load Training Data

    filename = "/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_ActDeAct_Mar1_23.xlsx"
    df_br1_actdeact = pd.read_excel(filename, sheet_name="Bioreactor1")
    df_br2_actdeact = pd.read_excel(filename, sheet_name="Bioreactor2")

    # Truncate data to remove initial lag phase
    time_cutoff = 18
    df_br1_trunc_actdeact = df_br1_actdeact[df_br1_actdeact["BatchTime"] > time_cutoff].copy()
    df_br2_trunc_actdeact = df_br2_actdeact[df_br2_actdeact["BatchTime"] > time_cutoff].copy()

    df_br1_trunc_actdeact["BatchTime"] = df_br1_trunc_actdeact["BatchTime"] - df_br1_trunc_actdeact["BatchTime"].iloc[0]
    df_br2_trunc_actdeact["BatchTime"] = df_br2_trunc_actdeact["BatchTime"] - df_br2_trunc_actdeact["BatchTime"].iloc[0]

    # Smooth data using Savitzky-Golay filter
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html
    # Parameters
    window_size = 151
    poly_order = 3
    deriv = 0
    df_br1_trunc_actdeact["GrowthRateSmooth"] = savgol_filter(df_br1_trunc_actdeact["GrowthRate"], window_size, poly_order, deriv=deriv)
    df_br2_trunc_actdeact["GrowthRateSmooth"] = savgol_filter(df_br2_trunc_actdeact["GrowthRate"], window_size, poly_order, deriv=deriv)

    time_arr_actdeact = np.arange(0, df_br1_trunc_actdeact["BatchTime"].iloc[-1], 0.5)
    mu_arr_actdeact = np.interp(time_arr_actdeact, df_br1_trunc_actdeact["BatchTime"], df_br1_trunc_actdeact["GrowthRateSmooth"])
    df_br1_trunc_actdeact["Phase"] = df_br1_trunc_actdeact["Phase"].str.extract('_(.+)%_')[0].astype(float)/100
    pulse_arr_actdeact = np.interp(time_arr_actdeact, df_br1_trunc_actdeact["BatchTime"], df_br1_trunc_actdeact["Phase"])

    # Split dataframe by Phase

    df_br1_trunc_actdeact_grouped = df_br1_trunc_actdeact.groupby("Phase")
    df_br2_trunc_actdeact_grouped = df_br2_trunc_actdeact.groupby("Phase")

    keys_br1_actdeact = list(df_br1_trunc_actdeact_grouped.groups.keys())
    keys_br2_actdeact = list(df_br2_trunc_actdeact_grouped.groups.keys())

    keys_add_br1 = []
    keys_add_br2 = []

    mu_mean_br1_actdeact = []
    mu_std_br1_actdeact = []
    mu_mean_br2_actdeact = []
    mu_std_br2_actdeact = []

    rangeme = 20

    for key in keys_br1_actdeact:
        df = df_br1_trunc_actdeact_grouped.get_group(key)
        mu_mean_br1_actdeact.append(df["GrowthRateSmooth"].iloc[-rangeme:].mean())
        mu_std_br1_actdeact.append(df["GrowthRateSmooth"].iloc[-rangeme:].std())
        # df = df_br2_trunc_actdeact_grouped.get_group(key)
        # mu_mean_br2.append(df["GrowthRateSmooth"].iloc[-rangeme:].mean())
        # mu_std_br2.append(df["GrowthRateSmooth"].iloc[-rangeme:].std())
        keys_add_br1.append(key)

    for key in keys_br2_actdeact:
        df = df_br2_trunc_actdeact_grouped.get_group(key)
        mu_mean_br2_actdeact.append(df["GrowthRateSmooth"].iloc[-rangeme:].mean())
        mu_std_br2_actdeact.append(df["GrowthRateSmooth"].iloc[-rangeme:].std())
        # df = df_br2_trunc_actdeact_grouped.get_group(key)
        # mu_mean_br2.append(df["GrowthRateSmooth"].iloc[-rangeme:].mean())
        # mu_std_br2.append(df["GrowthRateSmooth"].iloc[-rangeme:].std())

        if '_0%' in key:
            keys_add_br2.append(0)
        elif '_10%' in key:
            keys_add_br2.append(0.1)

    keys_plot = keys + keys_add_br1 + keys_add_br2
    mu_plot = mu_mean_br1 + mu_mean_br1_actdeact + mu_mean_br2_actdeact
    mu_plot = np.array(mu_plot)
    keys_plot = np.array(keys_plot)

    mu_plot = mu_plot[np.argsort(keys_plot)]
    keys_plot = keys_plot[np.argsort(keys_plot)]

    keys_unique = np.unique(keys_plot)
    mu_unique = []
    mu_std_unique = []

    for key in keys_unique:
        mu_unique.append(mu_plot[keys_plot == key].mean())
        mu_std_unique.append(mu_plot[keys_plot == key].std())


    df_pid = pd.read_excel("/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_PID_Feb17_23.xlsx")

    time_arr_pid_raw = df_pid["time"].to_numpy() - df_pid["time"].to_numpy()[0]
    mu_arr_pid_raw = df_pid["mu"].to_numpy()
    pulse_arr_pid_raw = df_pid["u"].to_numpy()

    time_arr_pid_raw = time_arr_pid_raw[1:-10]
    mu_arr_pid_raw = mu_arr_pid_raw[1:-10]
    pulse_arr_pid_raw = pulse_arr_pid_raw[1:-10]

    time_arr_pid = np.arange(0, time_arr_pid_raw[-1], 0.5)
    mu_arr_pid_unsmooth = np.interp(time_arr_pid, time_arr_pid_raw, mu_arr_pid_raw)
    pulse_arr_pid_unsmooth = np.interp(time_arr_pid, time_arr_pid_raw, pulse_arr_pid_raw)


    # Smooth data using Savitzky-Golay filter
    mu_arr_pid = savgol_filter(mu_arr_pid_unsmooth, 8, 3, deriv=0)
    pulse_arr_pid = pulse_arr_pid_unsmooth

    df_pid2 = pd.read_excel("/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_PID_Feb17_23_2.xlsx")

    time_arr_pid_raw = df_pid2["time"].to_numpy() - df_pid2["time"].to_numpy()[0]
    mu_arr_pid2_raw = df_pid2["mu"].to_numpy()
    pulse_arr_pid_raw = df_pid2["u"].to_numpy()

    time_arr_pid_raw = time_arr_pid_raw[1:-10]
    mu_arr_pid2_raw = mu_arr_pid2_raw[1:-10]
    pulse_arr_pid_raw = pulse_arr_pid_raw[1:-10]

    time_arr_pid2 = np.arange(0, time_arr_pid_raw[-1], 0.5)
    mu_arr_pid2_unsmooth = np.interp(time_arr_pid, time_arr_pid_raw, mu_arr_pid2_raw)
    pulse_arr_pid2_unsmooth = np.interp(time_arr_pid, time_arr_pid_raw, pulse_arr_pid_raw)

    # Smooth data using Savitzky-Golay filter
    mu_arr_pid2 = savgol_filter(mu_arr_pid2_unsmooth, 8, 3, deriv=0)
    pulse_arr_pid2 = pulse_arr_pid2_unsmooth

    df_mpc = pd.read_csv("/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_MPC_Aug18_23.csv")

    time_arr_mpc_raw = df_mpc["time"].to_numpy() - df_mpc["time"].to_numpy()[0]
    mu_arr_mpc_raw = df_mpc["mu"].to_numpy()
    pulse_arr_mpc_raw = df_mpc["u"].to_numpy()

    time_arr_mpc_raw = time_arr_mpc_raw[1:]
    mu_arr_mpc_raw = mu_arr_mpc_raw[1:]
    pulse_arr_mpc_raw = pulse_arr_mpc_raw[1:]

    time_arr_mpc = np.arange(0, time_arr_mpc_raw[-1], 0.5)
    mu_arr_mpc_unsmooth = np.interp(time_arr_mpc, time_arr_mpc_raw, mu_arr_mpc_raw)
    pulse_arr_mpc_unsmooth = np.interp(time_arr_mpc, time_arr_mpc_raw, pulse_arr_mpc_raw)

    cutoff = 30
    time_arr_mpc = time_arr_mpc[cutoff:]
    mu_arr_mpc_unsmooth = mu_arr_mpc_unsmooth[cutoff:]
    pulse_arr_mpc_unsmooth = pulse_arr_mpc_unsmooth[cutoff:]

    # smooth data with savgol filter
    mu_arr_mpc = savgol_filter(mu_arr_mpc_unsmooth, 8, 3, deriv=0)
    pulse_arr_mpc = pulse_arr_mpc_unsmooth

    df_mpc2 = pd.read_csv("/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_MPC_Aug18_23_2.csv")

    time_arr_mpc_raw = df_mpc2["time"].to_numpy() - df_mpc2["time"].to_numpy()[0]
    mu_arr_mpc_raw = df_mpc2["mu"].to_numpy()
    pulse_arr_mpc_raw = df_mpc2["u"].to_numpy()

    time_arr_mpc_raw = time_arr_mpc_raw[1:]
    mu_arr_mpc_raw = mu_arr_mpc_raw[1:]
    pulse_arr_mpc_raw = pulse_arr_mpc_raw[1:]

    time_arr_mpc2 = np.arange(0, time_arr_mpc_raw[-1], 0.5)
    mu_arr_mpc2_unsmooth = np.interp(time_arr_mpc2, time_arr_mpc_raw, mu_arr_mpc_raw)
    pulse_arr_mpc2_unsmooth = np.interp(time_arr_mpc2, time_arr_mpc_raw, pulse_arr_mpc_raw)

    cutoff = 20
    time_arr_mpc2 = time_arr_mpc2[cutoff:]
    mu_arr_mpc2_unsmooth = mu_arr_mpc2_unsmooth[cutoff:]
    pulse_arr_mpc2_unsmooth = pulse_arr_mpc2_unsmooth[cutoff:]

    # smooth data with savgol filter
    mu_arr_mpc2 = savgol_filter(mu_arr_mpc2_unsmooth, 8, 3, deriv=0)
    pulse_arr_mpc2 = pulse_arr_mpc2_unsmooth

    df_mpc3 = pd.read_excel("/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_MPC_Sep20_BR1.xlsx")

    time_arr_mpc_raw = df_mpc3["time"].to_numpy() - df_mpc3["time"].to_numpy()[0]
    mu_arr_mpc_raw = df_mpc3["mu"].to_numpy()
    pulse_arr_mpc_raw = df_mpc3["u"].to_numpy()

    time_arr_mpc_raw = time_arr_mpc_raw[1:]
    mu_arr_mpc_raw = mu_arr_mpc_raw[1:]
    pulse_arr_mpc_raw = pulse_arr_mpc_raw[1:]

    time_arr_mpc3 = np.arange(0, time_arr_mpc_raw[-1], 0.5)
    mu_arr_mpc_unsmooth3 = np.interp(time_arr_mpc3, time_arr_mpc_raw, mu_arr_mpc_raw)
    pulse_arr_mpc_unsmooth3 = np.interp(time_arr_mpc3, time_arr_mpc_raw, pulse_arr_mpc_raw)

    cutoff = 0
    time_arr_mpc3 = time_arr_mpc3[cutoff:]
    mu_arr_mpc_unsmooth3 = mu_arr_mpc_unsmooth3[cutoff:]
    pulse_arr_mpc_unsmooth3 = pulse_arr_mpc_unsmooth3[cutoff:]

    # smooth data with savgol filter
    mu_arr_mpc3 = savgol_filter(mu_arr_mpc_unsmooth3, 8, 3, deriv=0)
    pulse_arr_mpc3 = pulse_arr_mpc_unsmooth3


    df_mpc4 = pd.read_excel("/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_MPC_Sep20_BR2.xlsx")

    time_arr_mpc_raw = df_mpc4["time"].to_numpy() - df_mpc4["time"].to_numpy()[0]
    mu_arr_mpc_raw = df_mpc4["mu"].to_numpy()
    pulse_arr_mpc_raw = df_mpc4["u"].to_numpy()

    time_arr_mpc_raw = time_arr_mpc_raw[1:]
    mu_arr_mpc_raw = mu_arr_mpc_raw[1:]
    pulse_arr_mpc_raw = pulse_arr_mpc_raw[1:]

    time_arr_mpc4 = np.arange(0, time_arr_mpc_raw[-1], 0.5)
    mu_arr_mpc4_unsmooth = np.interp(time_arr_mpc4, time_arr_mpc_raw, mu_arr_mpc_raw)
    pulse_arr_mpc4_unsmooth = np.interp(time_arr_mpc4, time_arr_mpc_raw, pulse_arr_mpc_raw)

    cutoff = 0
    time_arr_mpc4 = time_arr_mpc4[cutoff:]
    mu_arr_mpc4_unsmooth = mu_arr_mpc4_unsmooth[cutoff:]
    pulse_arr_mpc4_unsmooth = pulse_arr_mpc4_unsmooth[cutoff:]

    # smooth data with savgol filter
    mu_arr_mpc4 = savgol_filter(mu_arr_mpc4_unsmooth, 8, 3, deriv=0)
    pulse_arr_mpc4 = pulse_arr_mpc4_unsmooth

    #

    df_gru_mpc1 = pd.read_excel("/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/trainingData/SGy139_GRU_MPC_Dec7.xlsx")

    time_arr_gru_mpc1 = df_gru_mpc1["time"].to_numpy() - df_gru_mpc1["time"].to_numpy()[0]
    mu_arr_gru_mpc1 = df_gru_mpc1["mu"].to_numpy()
    pulse_arr_gru_mpc1 = df_gru_mpc1["u"].to_numpy()

    time_arr_gru_mpc1 = time_arr_gru_mpc1[1:]
    mu_arr_gru_mpc1 = mu_arr_gru_mpc1[1:]
    pulse_arr_gru_mpc1 = pulse_arr_gru_mpc1[1:]

    time_arr_gru_mpc1 = np.arange(0, time_arr_gru_mpc1[-1], 0.5)
    mu_arr_gru_mpc1_unsmooth = np.interp(time_arr_gru_mpc1, time_arr_gru_mpc1, mu_arr_gru_mpc1)
    pulse_arr_gru_mpc1_unsmooth = np.interp(time_arr_gru_mpc1, time_arr_gru_mpc1, pulse_arr_gru_mpc1)

    # smooth data with savgol filter
    mu_arr_gru_mpc1 = savgol_filter(mu_arr_gru_mpc1_unsmooth, 8, 3, deriv=0)
    pulse_arr_gru_mpc1 = pulse_arr_gru_mpc1_unsmooth

    return time_arr_multisetpoint, mu_arr_multisetpoint, pulse_arr_multisetpoint, \
            time_arr_actdeact, mu_arr_actdeact, pulse_arr_actdeact, \
            time_arr_pid, mu_arr_pid, pulse_arr_pid, \
            time_arr_pid2, mu_arr_pid2, pulse_arr_pid2, \
            time_arr_mpc, mu_arr_mpc, pulse_arr_mpc, \
            time_arr_mpc2, mu_arr_mpc2, pulse_arr_mpc2, \
            time_arr_mpc3, mu_arr_mpc3, pulse_arr_mpc3, \
            time_arr_mpc4, mu_arr_mpc4, pulse_arr_mpc4, \
            time_arr_gru_mpc1, mu_arr_gru_mpc1, pulse_arr_gru_mpc1, \
            keys_unique, mu_unique, mu_std_unique
                                        

def processData(time_array, mu_array, pulse_array, embed_dim=10, step_pred=1):
    mu = []
    L_past = []
    L_next = []
    mu_next = []
    time_past = []
    time_next = []
    if len(time_array)-step_pred < embed_dim:
        step_pred = len(time_array)-embed_dim-1
    for i in range(embed_dim, len(time_array)-step_pred):
        mu.append(mu_array[i-embed_dim:i])
        L_past.append(pulse_array[i-embed_dim:i-1])
        time_past.append(time_array[i-embed_dim:i-1])

        mu_next_append = []
        L_next_append = []
        time_next_append = []
        for j in range(1, step_pred+1):
            mu_next_append.append(mu_array[i-embed_dim+j:i+j])
            L_next_append.append(pulse_array[i-embed_dim+j:i+j-1])
            time_next_append.append(time_array[i-embed_dim+j:i+j-1])
        mu_next.append(mu_next_append)
        L_next.append(L_next_append)
        time_next.append(time_next_append)

    mu = np.array(mu)
    L_past = np.array(L_past)
    mu_next = np.array(mu_next)
    L_next = np.array(L_next)
    time_past = np.array(time_past)
    time_next = np.array(time_next)

    return mu, mu_next, L_past, L_next, time_past, time_next

