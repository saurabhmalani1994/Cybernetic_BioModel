import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root, fixed_point
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import savgol_filter



# Main function
def main():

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
    print(keys)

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
        print('key is', key)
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

    cutoff = 10
    time_arr_mpc = time_arr_mpc[cutoff:]
    mu_arr_mpc_unsmooth = mu_arr_mpc_unsmooth[cutoff:]
    pulse_arr_mpc_unsmooth = pulse_arr_mpc_unsmooth[cutoff:]

    # smooth data with savgol filter
    mu_arr_mpc = savgol_filter(mu_arr_mpc_unsmooth, 8, 3, deriv=0)
    pulse_arr_mpc = savgol_filter(pulse_arr_mpc_unsmooth, 8, 3, deriv=0)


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

    cutoff = 10
    time_arr_mpc2 = time_arr_mpc2[cutoff:]
    mu_arr_mpc2_unsmooth = mu_arr_mpc2_unsmooth[cutoff:]
    pulse_arr_mpc2_unsmooth = pulse_arr_mpc2_unsmooth[cutoff:]

    # smooth data with savgol filter
    mu_arr_mpc2 = savgol_filter(mu_arr_mpc2_unsmooth, 8, 3, deriv=0)
    pulse_arr_mpc2 = pulse_arr_mpc2_unsmooth

    def processData(time_array, mu_array, pulse_array, embed_dim=10, step_pred=1):
        mu = []
        L_past = []
        L_next = []
        mu_next = []
        if len(time_array)-step_pred < embed_dim:
            step_pred = len(time_array)-embed_dim-1
        for i in range(embed_dim, len(time_array)-step_pred):
            mu.append(mu_array[i-embed_dim:i])
            L_past.append(pulse_array[i-embed_dim:i-1])

            mu_next_append = []
            L_next_append = []
            for j in range(1, step_pred+1):
                mu_next_append.append(mu_array[i-embed_dim+j:i+j])
                L_next_append.append(pulse_array[i-embed_dim+j:i+j-1])
            mu_next.append(mu_next_append)
            L_next.append(L_next_append)

        mu = np.array(mu)
        L_past = np.array(L_past)
        mu_next = np.array(mu_next)
        L_next = np.array(L_next)

        return mu, mu_next, L_past, L_next

    import torch

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = 'cpu'

    # Multilayer Perceptron
    class LatentRHS(torch.nn.Module):
        def __init__(self, encoder_params, decoder_params, latent_dim, functional_params, maxdt, device):
            super(LatentRHS, self).__init__()
            self.encoder_input_size, self.encoder_hidden_size, self.encoder_num_layers = encoder_params
            self.decoder_hidden_size, self.decoder_num_layers, self.decoder_output_size = decoder_params
            self.latent_dim = latent_dim
            self.functional_controlinput_size, self.functional_hidden_size, self.functional_num_layers = functional_params

            self.encoder = torch.nn.Sequential()
            self.encoder.add_module("input_layer", torch.nn.Linear(self.encoder_input_size, self.encoder_hidden_size))
            self.encoder.add_module("SiLU Activation", torch.nn.SiLU())
            for i in range(self.encoder_num_layers-1):
                self.encoder.add_module("hidden_layer_{}".format(i), torch.nn.Linear(self.encoder_hidden_size, self.encoder_hidden_size))
                self.encoder.add_module("SiLU Activation", torch.nn.SiLU())
            self.encoder.add_module("output_layer", torch.nn.Linear(self.encoder_hidden_size, self.latent_dim))
            self.encoder.add_module("Sigmoid Activation", torch.nn.Sigmoid())

            self.decoder = torch.nn.Sequential()
            self.decoder.add_module("input_layer", torch.nn.Linear(self.latent_dim, self.decoder_hidden_size))
            self.decoder.add_module("SiLU Activation", torch.nn.SiLU())
            for i in range(self.decoder_num_layers-1):
                self.decoder.add_module("hidden_layer_{}".format(i), torch.nn.Linear(self.decoder_hidden_size, self.decoder_hidden_size))
                self.decoder.add_module("SiLU Activation", torch.nn.SiLU())
            self.decoder.add_module("output_layer", torch.nn.Linear(self.decoder_hidden_size, self.decoder_output_size))

            self.functional = torch.nn.Sequential()
            self.functional.add_module("input_layer", torch.nn.Linear(self.latent_dim + self.functional_controlinput_size, self.functional_hidden_size))
            self.functional.add_module("SiLU Activation", torch.nn.SiLU())
            for i in range(self.functional_num_layers-1):
                self.functional.add_module("hidden_layer_{}".format(i), torch.nn.Linear(self.functional_hidden_size, self.functional_hidden_size))
                self.functional.add_module("SiLU Activation", torch.nn.SiLU())
            self.functional.add_module("output_layer", torch.nn.Linear(self.functional_hidden_size, self.latent_dim))
            self.functional.add_module("Sigmoid Activation", torch.nn.Sigmoid())

            self.device = device
            self.maxdt = maxdt
            self.time_constant_param = torch.nn.Parameter(torch.zeros(1, self.latent_dim) - 
                                                        torch.arange(self.latent_dim), requires_grad=True).to(self.device)

        def encode(self, x, u):
            x = torch.cat((x/0.2, u/0.1), dim=-1)
            return self.encoder(x)
        
        def decode(self, x):
            return self.decoder(x) * 0.2
        
        def functional_model(self, x, u):
            x = torch.cat((x, u), dim=1)
            return self.functional(x)
        
        def ODEs(self, x, u):
            f = self.functional_model(x, u)
            dxdt = (10**self.time_constant_param) * (f - x)
            return dxdt
        
        def RK4(self, x, u, dt):
            k1 = self.ODEs(x, u)
            k2 = self.ODEs(x + dt/2 * k1, u)
            k3 = self.ODEs(x + dt/2 * k2, u)
            k4 = self.ODEs(x + dt * k3, u)
            x_next = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
            return x_next

        def latent_prediction(self, x, u_arr, dt):
            x_out = []
            for i in range(u_arr.shape[1]):
                if u_arr.ndim == 2:
                    u = u_arr[:, [i]]
                else:
                    u = u_arr[..., [i], -1]
                cum_dt = torch.tensor(0).to(self.device)
                while dt > cum_dt:
                    dt1 = torch.clamp(dt-cum_dt, max=self.maxdt)
                    x = self.RK4(x, u, dt1)
                    cum_dt = cum_dt + dt1
                x_out.append(x)
            x_out = torch.stack(x_out, dim=1)
            return x_out


        def forward(self, x, u_past, u_arr, dt):
            x = self.encode(x, u_past)
            x_out = self.latent_prediction(x, u_arr, dt)
            x_out = self.decode(x_out)
            x_out = x_out[..., -1]
            return x_out

    embed_dim = 14
    step_pred = 20

    def process_thisdata(step_pred):
        mu_pid, mu_next_pid, L_past_pid, L_arr_pid = processData(time_arr_pid, mu_arr_pid, pulse_arr_pid, embed_dim=embed_dim, step_pred=step_pred)
        mu_pid2, mu_next_pid2, L_past_pid2, L_arr_pid2 = processData(time_arr_pid2, mu_arr_pid2, pulse_arr_pid2, embed_dim=embed_dim, step_pred=step_pred)
        mu_mpc, mu_next_mpc, L_past_mpc, L_arr_mpc = processData(time_arr_mpc, mu_arr_mpc, pulse_arr_mpc, embed_dim=embed_dim, step_pred=step_pred)
        mu_mpc2, mu_next_mpc2, L_past_mpc2, L_arr_mpc2 = processData(time_arr_mpc2, mu_arr_mpc2, pulse_arr_mpc2, embed_dim=embed_dim, step_pred=step_pred)
        mu_actdeact, mu_next_actdeact, L_past_actdeact, L_arr_actdeact = processData(time_arr_actdeact, mu_arr_actdeact, pulse_arr_actdeact, embed_dim=embed_dim, step_pred=step_pred)
        mu_multisetpoint, mu_next_multisetpoint, L_past_multisetpoint, L_arr_multisetpoint = processData(time_arr_multisetpoint, mu_arr_multisetpoint, pulse_arr_multisetpoint, embed_dim=embed_dim, step_pred=step_pred)

        # mu_train = torch.from_numpy(np.concatenate((mu_pid, mu_pid2, mu_mpc, mu_mpc2, mu_actdeact, mu_multisetpoint), axis=0)).float().to(device)
        # mu_next_train = torch.from_numpy(np.concatenate((mu_next_pid, mu_next_pid2, mu_next_mpc, mu_next_mpc2, mu_next_actdeact, mu_next_multisetpoint), axis=0)).float().to(device)
        # L_past_train = torch.from_numpy(np.concatenate((L_past_pid, L_past_pid2, L_past_mpc, L_past_mpc2, L_past_actdeact, L_past_multisetpoint), axis=0)).float().to(device)
        # L_arr_train = torch.from_numpy(np.concatenate((L_arr_pid, L_arr_pid2, L_arr_mpc, L_arr_mpc2, L_arr_actdeact, L_arr_multisetpoint), axis=0)).float().to(device)

        mu_train = torch.from_numpy(np.concatenate((mu_pid, mu_actdeact, mu_multisetpoint), axis=0)).float().to(device)
        mu_next_train = torch.from_numpy(np.concatenate((mu_next_pid, mu_next_actdeact, mu_next_multisetpoint), axis=0)).float().to(device)
        L_past_train = torch.from_numpy(np.concatenate((L_past_pid, L_past_actdeact, L_past_multisetpoint), axis=0)).float().to(device)
        L_arr_train = torch.from_numpy(np.concatenate((L_arr_pid,  L_arr_actdeact, L_arr_multisetpoint), axis=0)).float().to(device)

        return mu_train, mu_next_train, L_past_train, L_arr_train

    dt = 0.5
    embed_dim = 14

    encoder_input_size = embed_dim * 2 - 1
    encoder_hidden_size = 16
    encoder_num_layers = 1
    encoder_params = (encoder_input_size, encoder_hidden_size, encoder_num_layers)

    decoder_hidden_size = 16
    decoder_num_layers = 1
    decoder_output_size = 1
    decoder_params = (decoder_hidden_size, decoder_num_layers, decoder_output_size)

    latent_dim = 3

    functional_controlinput_size = 1
    functional_hidden_size = 16
    functional_num_layers = 2
    functional_params = (functional_controlinput_size, functional_hidden_size, functional_num_layers)

    max_dt = torch.tensor(0.13).to(device)
    model = LatentRHS(encoder_params, decoder_params, latent_dim, functional_params, max_dt, device).to(device)

    def newtonRaphson(x0, f, fprime, maxiter=100, tol=1e-6):
        x = x0.T
        for i in range(maxiter):
            dx = torch.matmul(torch.inverse(fprime(x)), f(x))
            x = x - dx
            if torch.max(torch.abs(dx/x)) < tol:
                break
        return x.T

    def model_ss_pred(model, u_arr):
        ss = []

        for u in u_arr:
            u = torch.tensor(u).float().to(device).unsqueeze(0).unsqueeze(0)
            x0 = torch.zeros(latent_dim).float().to(device).unsqueeze(0) + 0.5

            model_dxdt_torch = lambda x: model.ODEs(x.T, u).T
            model_d2xdt2_torch = lambda x: torch.autograd.functional.jacobian(model_dxdt_torch, x).squeeze()

            x_fp_torch_newton = newtonRaphson(x0, model_dxdt_torch, model_d2xdt2_torch, maxiter=100, tol=1e-5)

            mu = model.decode(x_fp_torch_newton)

            ss.append(mu)

        ss = torch.stack(ss, dim=0).squeeze()

        return ss


    from tqdm import tqdm, trange

    dt = torch.tensor(0.5).to(device)
    max_dt = torch.tensor(0.13).to(device)
    model = LatentRHS(encoder_params, decoder_params, latent_dim, functional_params, max_dt, device).to(device)

    # Training parameters
    num_epochs = 2000
    lr = 0.01
    batch_size =  64

    # Loss Weights
    # https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8619475
    beta = 1
    gamma = 1
    delta = 1


    # Train the model
    train_loss_list = []
    val_loss_list = []

    max_step_pred = 20

    step_pred_array = np.array([1,2,3,4,5,10,15,20])
    step_pred_array = np.arange(1, 21, 1)

    epoch_arr = np.ones((len(step_pred_array))) * num_epochs
    # epoch_arr[0] = 2000
    # epoch_arr[-1] = 2000

    train_loss, val_loss = 0, 0

    for i, step_pred in enumerate(step_pred_array):
        mu_train, mu_next_train, L_past_train, L_arr_train = process_thisdata(step_pred)

        # print(mu_train.shape, mu_next_train.shape, L_past_train.shape, L_arr_train.shape)

        # Create dataset
        dataset = torch.utils.data.TensorDataset(mu_train, mu_next_train, L_past_train, L_arr_train)

        # Split into train and val
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

        # Create dataloader
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=True)

        # Loss and optimizer and scheduler
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(epoch_arr[i-1]), eta_min=0.0001)
        # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=200, threshold=0.0001, threshold_mode='rel', cooldown=0, min_lr=0, eps=1e-08, verbose=False)
            
        pbar = trange(int(epoch_arr[i-1]), leave=False, desc="Step Prediction: {}, Train Loss: {:.4e}, Val Loss: {:.4e}".format(step_pred, train_loss, val_loss))

        for epoch in pbar:
            train_loss = 0
            for i, (mu, mu_next, L_past, L_arr) in enumerate(train_loader):
                # Move tensors to the configured device
                mu = mu.to(device)
                mu_next = mu_next.to(device)
                L_past = L_past.to(device)
                L_arr = L_arr.to(device)

                
                latent_now = model.encode(mu, L_past)
                latent_next = model.encode(mu_next, L_arr)

                latent_next_pred = model.latent_prediction(latent_now, L_arr, dt)
                mu_now_pred = model.decode(latent_now)
                mu_next_pred = model.decode(latent_next)
                mu_next_pred2 = model.decode(latent_next_pred)

                # Steady State Errors
                ss_steady_state = model_ss_pred(model, keys_unique)
                ss_true = torch.tensor(mu_unique).float().to(device)
                loss_ss = criterion(ss_steady_state, ss_true)
                
                # print(mu.shape, mu_now_pred.shape, mu_next.shape, mu_next_pred.shape, mu_next_pred2.shape)

                # Losses
                loss1 = criterion(latent_next, latent_next_pred) # Loss of next time step prediction in latent space
                loss2 = criterion(mu[...,[-1]], mu_now_pred) # Autoencoder loss in current time step
                loss3 = criterion(mu_next[...,[-1]], mu_next_pred) # Autoencoder loss in next time step
                loss4 = criterion(mu_next[...,[-1]], mu_next_pred2) # Loss of next time step prediction in mu space

                loss = beta * loss1 + loss2 + loss3 + gamma * loss4 + delta * loss_ss


                # Backward and optimize
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss += loss4.item()
            
            train_loss /= len(train_loader)
            
            # Validate the model
            model.eval()
            with torch.no_grad():
                val_loss = 0
                for mu, mu_next, L_past, L_arr in val_loader:
                    mu = mu.to(device)
                    mu_next = mu_next.to(device)
                    L_past = L_past.to(device)
                    L_arr = L_arr.to(device)

                    latent_now = model.encode(mu, L_past)
                    latent_next = model.encode(mu_next, L_arr)

                    latent_next_pred = model.latent_prediction(latent_now, L_arr, dt)
                    mu_now_pred = model.decode(latent_now)
                    mu_next_pred = model.decode(latent_next)
                    mu_next_pred2 = model.decode(latent_next_pred)

                    # Losses
                    loss1 = criterion(latent_next, latent_next_pred) # Loss of next time step prediction in latent space
                    loss2 = criterion(mu[...,[-1]], mu_now_pred) # Autoencoder loss in current time step
                    loss3 = criterion(mu_next[...,[-1]], mu_next_pred) # Autoencoder loss in next time step
                    loss4 = criterion(mu_next[...,[-1]], mu_next_pred2) # Loss of next time step prediction in mu space

                    loss = beta * loss1 + loss2 + loss3 + gamma * loss4 + delta * loss_ss

                    val_loss += loss4.item()

                val_loss /= len(val_loader)

            train_loss_list.append(train_loss)
            val_loss_list.append(val_loss)

            # print("Step Prediction: {}, Epoch: {}, Train Loss: {:.4e}, Val Loss: {:.4e}".format(step_pred, epoch, train_loss, val_loss))
            pbar.set_description("Step Prediction: {}, Train Loss: {:.4e}, Val Loss: {:.4e}".format(step_pred, train_loss, val_loss))
            scheduler.step()

        filename = "latentRHS.pt"
        filepath = "/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/DataDriven/savedModels/" + filename

        print("Step Prediction: {}, Train Loss: {:.4e}, Val Loss: {:.4e}".format(step_pred, train_loss, val_loss))

        # Save model
    overwrite = True
    filename = "latentRHS.pt"
    filepath = "/home/smalani/Cybernetic_BioModel/optogenetic_model_fits/June152023Onwards/DataDriven/savedModels/" + filename

    if overwrite:
        torch.save(model.state_dict(), filepath)


if __name__ == "__main__":
    main()