import numpy as np

import matplotlib.pyplot as plt
import matplotlib.animation as animation


plt.rcParams['font.size'] = 14
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.grid"] = True


def plot_init_state(ax, mech, **kwargs):
    lines = []
    for link in mech.links:
        line, = ax.plot(mech.points[link].T[0], mech.points[link].T[1], **kwargs)
        lines.append(line)

    ax.set_aspect("equal")
    return lines
    
    
def plot_inter_state(lines, mech, sol):
    for j, link in enumerate(mech.links):
            lines[j].set_xdata(sol[link.T[0]])
            lines[j].set_ydata(sol[link.T[1]])
    return lines


def get_mechanism_bounding_box(sol_total, margin = 0.05):
    """
    Calculate a bounding box that contains points from all mechanism states.
    
    Parameters
    ----------
    sol_total  : array of shape (n_frames, n_dof)
              columns = [xA, yA, xB, yB, ...]
    margin  : fractional padding added on each side (0.05 = 5%)
    
    Returns
    -------
    (x_min, x_max, y_min, y_max) : floats, ready to pass to ax.set_xlim / ylim
    """
    x_coords = sol_total[:, 0::2]
    y_coords = sol_total[:, 1::2]

    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()

    x_pad = (x_max - x_min) * margin
    y_pad = (y_max - y_min) * margin

    return x_min - x_pad, x_max + x_pad, y_min - y_pad, y_max + y_pad
    
    
def save_anim_gif(filepath, mech, sol_total, fps=15, dpi=150, mode="fb",
                  writer='pillow'):
    size = sol_total.shape[0]
    
    x_min, x_max, y_min, y_max = get_mechanism_bounding_box(sol_total)
    
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(9, 4))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    
    lines = plot_init_state(ax, mech)
    lines = plot_inter_state(lines, mech, sol_total[-1])

    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$, мм")
    ax.set_ylabel(r"$y$, мм")

    fig.tight_layout()

    def update_plot(i, lines):
        lines = plot_inter_state(lines, mech, sol_total[i])
        
    if mode == "f":
        frames = size - 1
    elif mode == "b":
        frames = list(range(size - 1, 0, -1))
    elif mode == "fb":
        frames_f = list(range(size - 1))
        frames_b = list(range(size - 2, 0, -1))
        frames = frames_f + frames_b
            
    ani = animation.FuncAnimation(fig, 
                                  lambda i: update_plot(i, lines), 
                                  frames=frames)
    ani.save(filepath, writer=writer, fps=fps, dpi=dpi)