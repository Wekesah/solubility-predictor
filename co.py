import numpy as np
import matplotlib.pyplot as plt

acid_vol = 25.0   # mL of HCl
acid_conc = 0.1   # mol/L
base_conc = 0.1   # mol/L NaOH
up
volumes = np.linspace(0, 50, 501)   # mL of NaOH added
ph = []

for v in volumes:
    acid_mol = acid_conc * acid_vol / 1000
    base_mol = base_conc * v / 1000
    total_vol = (acid_vol + v) / 1000
    excess = (acid_mol - base_mol) / total_vol
    if excess > 1e-9:
        ph.append(-np.log10(excess))
    elif excess < -1e-9:
        ph.append(14 + np.log10(-excess))
    else:
        ph.append(7)

plt.plot(volumes, ph)
plt.xlabel("Volume of NaOH added (mL)")
plt.ylabel("pH")
plt.title("Titration curve: HCl vs NaOH")
plt.grid(True)
plt.show()