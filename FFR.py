import numpy as np
from dataclasses import dataclass
import MDAnalysis as mda
from MDAnalysis.lib.distances import calc_dihedrals
import copy


class Dihedral:
    def __init__(self, dihedral_entry):
        [self.dihedral_type, self.atom_idx_1, self.atom_idx_2, self.atom_idx_3, self.atom_idx_4, self.multi_1, self.k_1, self.period_1, self.multi_2, self.k_2, self.period_2, self.multi_3, self.k_3, self.period_3, self.j3_ref] = dihedral_entry
        self.variables = [self.k_1, self.period_1, self.k_2, self.period_2, self.k_3, self.period_3]

    def energy(self, frame_xyz):
        phi = self.compute_dihedral_angle(frame_xyz)
        E = self.k_1*(1 + jnp.cos(self.multi_1*dihedral_angle - self.period_1)) + self.k_2*(1 + jnp.cos(self.multi_2*dihedral_angle - self.period_2)) + self.k_3*(1 + jnp.cos(self.multi_3*dihedral_angle - self.period_3))
        return E
    
    def compute_dihedral_angle(self, frame_xyz):
        phi = calc_dihedrals(frame_xyz[self.atom_idx_1], frame_xyz[self.atom_idx_2], frame_xyz[self.atom_idx_3], frame_xyz[self.atom_idx_4])
        return phi

    def update(self, gradients):
        for idx,val in enumerate(self.variables)
            val-=0.1*gradients[idx]
        

    def compute_j3(self, frame_xyz)
        phi = self.compute_dihedral_angles(frame_xyz)
        J3 = 9.67*jnp.cos(phi)**2 - 2.03*jnp.cos(phi)
        return J3
        
        

@dataclass
class FF:
    trajectory: str
    parameter_input_fil: str
    iterations: int
    alpha: float
    beta: float
    sigma: float


    def optimize(self):
        self.read_input_fil()
        self.make_dihedral_objects()
        i = 1
        while i<=iterations:
            chi_squared = self.chi_loss()
            D_KL = self.D_KL_compute()
            Loss = chi_squred + self.alpha*D_KL
            gradients = jnp.grad(Loss)
            for idx, dihedral_object in enumerate(self.dihedral_objects):
                dihedral_object.update(gradients)
            i+=1
        return self.dihedral_objects
        

    def read_input_fil(self):
        dihedral_list = []
        for line in self.trajectory.readlines():
            dihedral_list.append(line.split(' '))
        return dihedral_list
    
    def make_dihedral_objects(self):
        dihedral_list = read_input_fil(self.trajectory)
        i= 0
        dihedral_group = []
        for idx, dihedral_multi in dihedral_list:
            if ((idx==0) or (dihedral_multi[0]!=dihedral_list[idx-1][0])):
                dihedral_group.append(dihedral_multi)
            else:
                dihedral_group[-1].append(dihedral_multi[1:])
        self.dihedral_objects = [Dihedral(dihedral_entry) for dihedral_entry in dihedral_group]
        self.initial_dihedral_objects = copy.deepcopy(self.dihedral_objects)

    def chi_loss(self):
        j3_exp = np.zeros(len(self.dihedral_objects))
        u = mda.Universe(self.trajectory, self.trajectory)
        number_of_frames = u.trajectory.n_frames
        weight_list = np.zeros(number_of_frames)
        dihedral_list = np.zeros((number_of_frames,len(self.dihedral_objects)))
        for f_idx,ts in enumerate(u.trajectory):
            frame_xyz = u.atoms.positions
            delta_E = 0
            for idx, dihedral_object in enumerate(self.dihedral_objects):
                delta_E += get_delta_E(dihedral_object, self.initial_dihedral_objects[idx], frame_xyz)
                j3_dih  = dihedral_object.compute_j3(frame_xyz)
                dihedral_list[f_idx][idx] = j3_dih
                if f_idx==0:
                    j3_exp[idx]=dihedral_object.j3_ref
            weight = jnp.exp(-self.beta*delta_E)
            weight_list[f_idx].append(weight)
        j3_reweighted = weight_list[:,None]*dihedral_list
        j3_reweighted= jnp.sum(j3_reweighted, axis=0)/jnp.sum(weigh_list)
        chi_loss = jnp.sum(j3_reweighted - j3_exp)**2/(2*self.sigma**2)
        return chi_loss
            

 
    def D_KL_compute(self):
        term_1, term_2, Z_reweight = 0, 0, 0
        u = mda.Universe(self.trajectory, self.trajectory)
        number_of_frames = u.trajectory.n_frames
        for ts in u.trajectory:
            frame_xyz = u.atoms.positions
            delta_E = 0
            for idx, dihedral_object in enumerate(self.dihedral_objects):
                delta_E += get_delta_E(dihedral_object, self.initial_dihedral_objects[idx],frame_xyz)
            frame_weight = jnp.exp(-self.beta*delta_E)
            Z_reweight += frame_weight
            term_1 += delta_E*frame_weight
            term_2 += jnp.exp(-self.beta*delta_E)
        term_1= -term_1/Z*self.beta
        term_2 = -jnp.log(term_2/number_of_frames)
        D_KL = term_1 + term_2
        return D_KL
        
            
    def get_delta_E(dihedral_object, initial_dihedral_object, frame_xyz):
        E_phi, E_0 = dihedral_object.energy(frame_xyz), initial_dihedral_object.energy(frame_xyz)
        delta_E = E_phi - E_0
        return delta_E
