import numpy as np


from core import setup_solver, solve_mechanism
from utils import load_data
from postproc import save_anim_gif


def main():
    input_directory = 'inputs'
    input_fname = '2D_plane_MLG'
    a_end = np.deg2rad(130.0)
    beta_end = np.deg2rad(87.0)

    method = "hybr"
    tol = 1e-9
    da = np.deg2rad(1.0)
    maxiter = 360

    mech = load_data(f"{input_directory}/{input_fname}.dat")
    r_fun, b_fun, J_fun = setup_solver(mech)
    
    def stop_crit(x0, x, itr):
        a = np.atan2(*(x[mech.links][mech.drive[0]][0] - 
                       x[mech.links][mech.drive[0]][1]))
        beta = -np.atan2(*(x[mech.links][5][1] - x[mech.links][5][0]))
        print(f"alpha={np.rad2deg(a): 5.2f} beta={np.rad2deg(beta): 5.2f}")
        return ((a > a_end) or (beta > beta_end)) or (itr > maxiter)
    
    def stop_crit2(x0, x, itr):
        return itr > maxiter
    
    results = solve_mechanism(mech, r_fun, b_fun, J_fun, stop_crit, da,
                              f"outputs/{input_fname}_results.dat", 
                              tol=tol, method=method)
    
    save_anim_gif(f"outputs/{input_fname}_anim.gif", 
                  mech, results["q"], mode="f", dpi=150)


if __name__ == "__main__":
    main()