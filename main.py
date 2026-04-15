import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution, NonlinearConstraint, minimize

from core import setup_solver, solve_mechanism
from utils import load_data
from postproc import save_anim_gif, plot_init_state, plot_inter_state, get_mechanism_bounding_box

from optimization import LivePlotter, objective, constraint1, constraint2, constraint3, constraint4, constraint5, constraint6

import re

def update_coordinates_formatted(filepath, params):
    """
    Same as above but preserves the original number formatting style (width + decimals).
    
    Parameters:
        filepath (str): Path to the .dat file.
        params (list or tuple): [xA, yA, xB, yB] - new coordinates for points A and B.
    """
    xA, yA, xB, yB = params

    with open(filepath, 'r') as f:
        lines = f.readlines()

    updated_lines = []
    for line in lines:
        if re.match(r'^\s*A\s+[-\d.]+\s+[-\d.]+', line):
            line = f"A         {xA:<10.4f}   {yA:.4f}\n"
        elif re.match(r'^\s*B\s+[-\d.]+\s+[-\d.]+', line):
            line = f"B         {xB:<10.4f}   {yB:.4f}\n"
        updated_lines.append(line)

    with open(filepath, 'w') as f:
        f.writelines(updated_lines)


def get_efficiency(s, F):
    return np.trapezoid(F, s) / (np.max(F) * np.max(s))


def main(filepath):
    a_end = np.deg2rad(83.0)
    beta_end = np.deg2rad(76.2)

    method = "hybr"
    tol = 1e-9
    da = np.deg2rad(0.5)
    maxiter = 1000

    mech = load_data(filepath)
    r_fun, b_fun, J_fun = setup_solver(mech)

    beta0 = -np.atan2(*(mech.points[mech.links][8][0] - mech.points[mech.links][8][1]))
    
    def stop_crit(x0, x, itr):
        a = np.atan2(*(x[mech.links][mech.drive[0]][0] - 
                       x[mech.links][mech.drive[0]][1]))
        beta = -np.atan2(*(x[mech.links][8][0] - x[mech.links][8][1])) - beta0
        #print(f"alpha={np.rad2deg(a): 5.2f} beta={np.rad2deg(beta): 5.2f}")
        return ((a > a_end) or (beta > beta_end)) or (itr > maxiter)
    
    def stop_crit2(x0, x, itr):
        return itr > maxiter
    
    loaded_points = [{'name': 'F', 'load': -611.0 * 1.3, 'dof': 'Y'}, 
                     {'name': 'H', 'load': -9.0 * 1.3, 'dof': 'Y'}, 
                     {'name': 'I', 'load': -11.0 * 1.3, 'dof': 'Y'}]
    
    results = solve_mechanism(mech, r_fun, b_fun, J_fun, stop_crit, da,
                              f"outputs/{input_fname}_results.dat", 
                              static=True, 
                              loaded_points = loaded_points,
                              link_ids=[1],
                              tol=tol, method=method)
    
    s = (results["strokes"][:, :, 1] - results["strokes"][0, :, 1]).flatten()
    F = results["normal_forces"][:, :, 1].flatten()
    N = s.shape[0]
    beta = np.rad2deg(-np.atan2(*(results["q"][:, mech.links[8][0]] - results["q"][:, mech.links[8][1]]).T))
    beta = beta - beta[0]

    h1 = results["q"][0, 2 * 6 + 1] - results["q"][-1, 2 * 6 + 1]
    h2 = results["q"][0, 2 * 7 + 1] - results["q"][-1, 2 * 7 + 1]
    h3 = results["q"][0, 2 * 8 + 1] - results["q"][-1, 2 * 8 + 1]

    A_G = loaded_points[0]["load"] * h1 + loaded_points[1]["load"] * h2 + loaded_points[2]["load"] * h3
    A_P = np.abs(np.trapezoid(F, s))

    en_err = (A_P - A_G) / A_G * 100

    """
    fig, ax = plt.subplots(ncols=2, nrows=1, dpi=200)

    x_min, x_max, y_min, y_max = get_mechanism_bounding_box(results["q"])

    lines0 = plot_init_state(ax[0], mech, ls="-", marker="o", ms=2, c="k", lw=0.5, alpha=0.2)
    lines1 = plot_init_state(ax[0], mech, ls="-", marker="o", ms=2, c="k", lw=0.7, alpha=0.4)
    lines2 = plot_init_state(ax[0], mech, ls="-", marker="o", ms=2, c="k", lw=0.8, alpha=1.0)

    plot_inter_state(lines1, mech, results["q"][N // 2])
    plot_inter_state(lines2, mech, results["q"][-1])

    ax[0].set_xlim([x_min, x_max])
    ax[0].set_ylim([y_min, y_max])
    ax[0].set_xlabel("$x$, мм")
    ax[0].set_ylabel("$y$, мм")

    ax[1].plot(s, F, "k")
    ax[1].margins(0)
    ax[1].set_xlabel("$s$, мм")
    ax[1].set_ylabel("$F_{AB}$, кгс")
    ax[1].set_title(rf"$\eta_п = {get_efficiency(s, F):5.3f}$, $s^{{max}} = {np.max(s):5.2f}$ мм, $F_{{AB}}^{{max}} = {np.max(F):5.2f}$ кгс")

    fig.tight_layout()
    plt.show()
    
    save_anim_gif(f"outputs/{input_fname}_anim.gif", 
                  mech, results["q"], mode="f", dpi=150)

    """
    return get_efficiency(s, F), s, F, beta, en_err

"""
def objective(x, filepath):
    update_coordinates_formatted(filepath, x)
    eta = main(filepath)[0]
    if eta == np.nan or eta == np.inf or eta == -np.inf:
        return 0.0
    print(eta)
    return -eta


def callback_de(intermediate_result):
    fun = intermediate_result.fun
    nfev = intermediate_result.nfev
    nit = intermediate_result.nit
    if nit == 1:
        print(f"| niter | f evals |   obj func   |")
        print( "|-------|---------|--------------|")
    
    #maxcv = intermediate_result.maxcv
    print(f"| {nit:5d} | {nfev:7d} | {fun: 10.5E} |")
"""

if __name__ == "__main__":
    input_directory = 'inputs'
    input_fname = '2D_plane_MLG_optim'
    filepath = f"{input_directory}/{input_fname}.dat"

    eta, s, F, beta, en_err = main(filepath)
    print(eta)
    print(beta)
    print(en_err)

    method = "local" #"global" 
  
    # Initial (nominal) coordinates
    X0 = {
        "xA": 140.0,
        "yA":  60.0,
        "xB": 710.0,
        "yB": 130.0,
    }

    DELTA = 500.0   # ± mm search space

    bounds = [
    (X0["xA"] - DELTA, X0["xA"] + DELTA),   # xA
    (X0["yA"] - DELTA, X0["yA"] + DELTA),   # yA
    (X0["xB"] - DELTA, X0["xB"] + DELTA),   # xB
    (X0["yB"] - DELTA, X0["yB"] + DELTA),   # yB
    ]

    constr = [
    NonlinearConstraint(lambda x: constraint1(x, filepath), lb=-250.0, ub=-30.0),
    NonlinearConstraint(lambda x: constraint2(x, filepath), lb=30.0, ub=350.0),
    NonlinearConstraint(lambda x: constraint3(x, filepath, main, update_coordinates_formatted), lb=0, ub=np.inf),
    NonlinearConstraint(lambda x: constraint4(x, filepath, main, update_coordinates_formatted), lb=200, ub=np.inf),
    NonlinearConstraint(lambda x: constraint5(x, filepath), lb=50.0, ub=200.0),
    NonlinearConstraint(lambda x: constraint6(x, filepath), lb=30.0, ub=200.0),
    ]

    plotter = LivePlotter(filepath)

    if method == "global":
        result = differential_evolution(
            func        = lambda x: objective(x, filepath, main, update_coordinates_formatted),
            bounds      = bounds,
            strategy    = 'best1bin',    # classic DE strategy
            maxiter     = 1000,          # max generations
            popsize     = 15,            # population = popsize × n_params
            tol         = 1e-6,          # convergence tolerance
            mutation    = [0.5, 1.0],    # dithering: random F in [0.5, 1.0]
            recombination = 0.7,         # crossover probability (CR)
            seed        = 42,            # reproducibility
            polish      = True,          # L-BFGS-B local polish at the end
            disp        = True,          # scipy internal progress display
            workers     = 1,             # set to -1 to use all CPU cores*
            callback=lambda intermediate_result: plotter.callback(intermediate_result, filepath, main, update_coordinates_formatted), #callback=callback_de,
            constraints=constr,
        )
    elif method == "local":
        result = minimize(
            fun        = lambda x: objective(x, filepath, main, update_coordinates_formatted),
            x0 = list(X0.values()),
            method='COBYQA',
            callback=lambda intermediate_result: plotter.callback(intermediate_result, filepath, main, update_coordinates_formatted),
            constraints=constr,
            bounds      = bounds,
        )


    plt.ioff()
    print(f"\n✅ Optimization finished!")
    print(f"   Best value : {result.fun:.6f}")
    print(f"   Best params: {result.x}")
    print(f"   Iterations: {result.nit}")

    plt.show() 
