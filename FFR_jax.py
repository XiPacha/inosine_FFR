import jax as jnp
import numpy as np
import MDAnalysis as mda
from dataclasses import dataclass



@dataclass
class Dihedral_model:
    trajectory:str
    parameter_input_fil: str
    #iterations: int
    #alpha: float
    #beta: float
    #sigma: float
    
    def read_input_fil(self):
        self.atoms=[]
        self.parameters=[]
        self.exp_j3 = []
        for line in self.parameter_input_fil.readlines():
            lin_filt = line.split(' ')
            atoms = [int(lin_filt[0]), int(lin_filt[1]), int(lin_filt[2]), int(lin_filt[3])]
            self.atoms.append(atoms)
            parameters = [float(lin_filt[4]), float(lin_filt[5]), float(lin_filt[6]), float(lin_filt[7]), float(lin_filt[8]), float(lin_filt[9])]
            self.parameters.append(parameters)
            self.exp_j3.append(float(lin_filt[10]))



    def read_trajectory_fil(self):
        u = mda.Universe(self.trajectory, self.trajectory)
        selected_coordinates = []
        for atom_group in self.atoms:
            selected_coordinates.append(u.atoms[atom_group]).positions.copy() for ts in trajectory
        self.selected_coordinates = np.asarray(selected_coordinates) # (number_of_groups, frames,4, 3)
        

    def get_data(self):
        self.read_input_fil()
        self.read_trajectory_fil()
        self.selected_coordinates = jnp.numpy.array(self.selected_coordinates)
        self.parameters = jnp.numpy.array(self.parameters)
        self.exp_j3     = jnp.numpy.array(self.exp_j3)

        
def main(trajectory_fil, parameter_input_fil, iterations, alpha=1.0, beta=1.0/0.593, sigma=2.0):
    model = Dihedral_model(trajectory_fil, parameter_input_fil)
    model.get_data()
    optimization(model.selected_coordinates, model.parameters, model.exp_j3,iterations, alpha,beta,sigma)
    

def optimization(coordinations, parameters, exp_j3, iterations, alpha, beta, sigma):
    i=1
    p0 = parameters #does it copy?
    while i<=iterations:
        loss_i = loss_fn(p0, parameters, coordinates, exp_j3, [alpha, beta, sigma])
        grad_fn = jax.grad(loss_fn)
        grads  = grad_fn(parameters,p0, coordinates, exp_3, [alpha,beta,sigma])
        parameters = 0.05*(parameters - grads) #0.05 is dummy learning rate
        i+=1
        
    


def loss_fn(params,p0, coordinates, reference_data, hyper_parameters):
    return compute_loss(p0,params, coordinates, reference_data, hyper_parameters)



def compute_loss(p0, params, coordinates, reference_data, hyper_parameters):
    alpha, beta, sigma = [hyper_parameters]
    dihedrals = compute_dihedral(coordinates)
    J3_vals   = compute_j3_coupling(dihedrals)
    delta_Energies = compute_delta_Energies(dihedrals, p0, params) #(number of groups, number_of_frames)
    delta_Energies = jnp.sum(delta_Energies, axis=0) #<--- gives energies per frame
    frame_weight   = jnp.exp(-beta*delta_Energies)
    Z_reweight     = jnp.sum(frame_weight)
    D_KL1 = -beta*jnp.sum(delta_Energies*frame_weight)/Z_reweight
    D_KL2 = -jnp.log(jnp.mean(jnp.exp(-beta*delta_Energies)))
    D_KL_loss = D_KL1 + D_KL2
    j3_mean = compute_reweighted_j3_mean(J3_vals, delta_Energies, Z_reweight)
    chi2 = (reference_data - j3_mean)**2/(2*sigma**2)
    Loss = alpha*D_KL_loss + chi2
    return Loss
    
    
def compute_reweighted_j3_mean(J3_vals, delta_Energies, Z_reweight):
    j3_reweight = jnp.sum(j3_vals*delta_Energies[None,:], axis=1) #number of groups is left.
    j3_reweight = j3_reweight/Z_reweight[None,:]
    return j3_reweight


def compute_delta_Energies(dihedrals, p0, params): # need to take care of unit for dihedral angle
    E_psi = params[0]*(1+jnp.cos(1*dihedrals-params[1])) + params[2]*(1+jnp.cos(2*dihedrals-params[3])) + params[4]*(1+jnp.cos(3*dihedrals-params[5]))
    E_0   = p0[0]*(1+jnp.cos(1*dihedrals-p0[1])) + p0[2]*(1+jnp.cos(2*dihedrals-p0[3])) + p0[4]*(1+jnp.cos(3*dihedrals-p0[5]))
    delta_E = E_psi - E_0
    return delta_E

def compute_j3_coupling(dihedrals):
    J3=9.67*jnp.cos(dihedrals)**2-2.03*jnp.cos(dihedrals)
    return J3



def compute_dihedral(coordinates):
    v1,v2,v3,v4 = coordinates[:,:,0,:], coordinates[:,:,1,:], coordinates[:,:,2,:], coordinates[:,:,3,:]
    b1,b2,b3 = v2-v1, v3-v2, v4-v3
    n1 = jnp.cross(b1,b2)
    n2 = jnp.cross(b2,b3)
    b2_norm = b2/jnp.linalg.norm(b2, axis=-1, keepdims=True)
    m1 = jnp.cross(n1,b2_norm)
    x = jnp.sum(n1*n2, axis=-1)
    y = jnp.sum(m1*n2, axis=-1)
    return jnp.arctan2(y,x)





    


