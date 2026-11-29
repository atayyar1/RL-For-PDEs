## **Reinforcement Learning for Adaptive PDE Solving: A Space–Time Mesh-Free Framework** 

Ali Tayyar 

_Thesis Progress Document_ 

Version 1: November 24, 2026 

Supervised by: Dr. Joseph Bakarji 

American University of Beirut 

# **Abstract** 

This document records the ongoing development of a framework for solving partial differential equations (PDEs) using Reinforcement Learning (RL) in the context of mesh-free local reconstruction. The idea is to treat point placement in the space time domain as a sequential decision problem: rather than predefining a fixed grid, an agent learns _where_ to evaluate the solution next starting from the initial condition (IC), guided by a reward signal derived from accuracy and speed of the integration. 

The work reported in this document covers the first part of the project, which focuses on building the reconstruction _environment_ within which RL will operate within. This environment is based on a Taylor-constrained local linear predictor closely related to the Generalised Finite Difference Method (GFDM). We establish an error bound for the predictor, demonstrate that the method recovers classical finite difference (FD) stencils when used on a fixed grid, and validate a full space-time rollout on the advection-diffusion equations against the analytical and FD reference solutions. Open questions regarding neighbour selection, computational cost, and the RL formulation are identified. 

2 

# **Contents** 

|**Ab**|**stra**<br>|**ct**<br>|**2**<br><br>|
|---|---|---|---|
|**1**|**Intr**|**oducti**|**on**<br>**7**|
||1.1|Motiva|tion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>7|
|**2**|**Mat**|**hemat**|**ical Background**<br>**10**|
||2.1|Proble|m Setup: Local Linear Prediction<br>. . . . . . . . . . . . . . . . . . .<br>10|
||2.2|Taylor|Consistency Constraints<br>. . . . . . . . . . . . . . . . . . . . . . . .<br>10|
|||2.2.1|Matrix Formulation . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>11|
|||2.2.2|The Three Regimes and the Pseudoinverse . . . . . . . . . . . . . .<br>11|
|||2.2.3|Unifying Value and Derivative Reconstruction . . . . . . . . . . . .<br>12|
||2.3|Error|Bound . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>12|
||2.4|Stabili|ty: the Weight Norm and Error Accumulation**TO BE REVIEWED** 13|
||2.5|Incorp|orating the PDE as a Constraint . . . . . . . . . . . . . . . . . . . .<br>14|
|||2.5.1|Case 1: Pure Diffusion (_ut_ =_αuxx_) . . . . . . . . . . . . . . . . . .<br>14|
|||2.5.2|Case 2: Advection–Diffusion (_ut_+_c ux_ =_αuxx_)<br>. . . . . . . . . . .<br>15|
|||2.5.3|Substitution versus Augmentation . . . . . . . . . . . . . . . . . . .<br>16|
|||2.5.4|Reduction in Constraint Count<br>. . . . . . . . . . . . . . . . . . . .<br>17|
||2.6|Worke|d Example: Recovering the Explicit Heat Scheme . . . . . . . . . . .<br>17|
|**3**|**Rec**|**onstru**|**ction Environment**<br>**19**|
||3.1|Overvi|ew. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>19|
||3.2|Algori|thm: Space–Time GFDM Rollout<br>. . . . . . . . . . . . . . . . . . .<br>19|
||3.3|Constr|aint Matrix Choices . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>21|
|||3.3.1|Geometric admissibility of the stencil . . . . . . . . . . . . . . . . .<br>21|
|||3.3.2|Weight admissibility and stability constraints<br>. . . . . . . . . . . .<br>21|
|**4**|**Nu**|**merical**|**Experiments**<br>**23**|
||4.1|Exp 1:|Stencil Accuracy vs. # of Neighbours . . . . . . . . . . . . . . . . .<br>23|
|||4.1.1|Setup<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>23|
|||4.1.2|Results . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>23|
|||4.1.3|Discussion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>23|
||4.2|Experi|ment 2: Error Bound Verification<br>. . . . . . . . . . . . . . . . . . .<br>24|
||4.3|Experi|i<br>ment 3: Recovery of Standard FD Stencils<br>. . . . . . . . . . . . . .<br>24|
|||4.3.1|2nd-order (FTCS) stencil. . . . . . . . . . . . . . . . . . . . . . . .<br>24|
|||4.3.2|4th-order stencil. . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>24|
||4.4|Experi|ment 4: Full Space–Time Rollout<br>. . . . . . . . . . . . . . . . . . .<br>26|
|||4.4.1|Setup<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>26|



3 

_Contents_ 

4 

||4.4.2|Results . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>27|
|---|---|---|---|
||4.4.3|Discussion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>27|
|**5**<br>**Rei**|**nforce**|**ment Learning Formulation**|**30**|
|5.1|Motiva|tion for Learned Point Placement<br>. . . . . . . . . . . . . . . . .|. .<br>30|
|5.2|Proble|m Setup<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>31|
|5.3|The M|arkov Decision Process<br>. . . . . . . . . . . . . . . . . . . . . . .|. .<br>32|
||5.3.1|Discount Factor . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>32|
||5.3.2|State Space . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>32|
||5.3.3|Action Space<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>33|
||5.3.4|Termination . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>34|
||5.3.5|Reward<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>35|
||5.3.6|Reward Shaping. . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>36|
|5.4|Policy|Architecture . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>37|
||5.4.1|Generation 1: Fully Shared Policy . . . . . . . . . . . . . . . . .|. .<br>37|
||5.4.2|Generation 2 One Walker at a Time. . . . . . . . . . . . . . . .|. .<br>37|
||5.4.3|Generation 3 Factored (MultiDiscrete) Heads<br>. . . . . . . . . .|. .<br>38|
||5.4.4|Generation 3b Flattened Joint Action (current)<br>. . . . . . . . .|. .<br>38|
||5.4.5|Generation 4 Shared Encoder with Joint Softmax (proposed) . .|. .<br>39|
|5.5|Action|Masking . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>39|
|5.6|Admis|sibility Constraints under RL . . . . . . . . . . . . . . . . . . . .|. .<br>40|
|5.7|Traini|ng Setup<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>40|
|5.8|Result|s . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>42|
||5.8.1|Short horizons: convergence . . . . . . . . . . . . . . . . . . . .|. .<br>42|
||5.8.2|Long horizons: no convergence . . . . . . . . . . . . . . . . . . .|. .<br>42|
|5.9|Diagn|osis<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>43|
||5.9.1|Most episodes receive a constant reward<br>. . . . . . . . . . . . .|. .<br>43|
||5.9.2|Error growth is geometric, not linear . . . . . . . . . . . . . . .|. .<br>43|
||5.9.3|Where the amplification comes from<br>. . . . . . . . . . . . . . .|. .<br>43|
||5.9.4|Summary of the diagnosis<br>. . . . . . . . . . . . . . . . . . . . .|. .<br>44|
|5.10|Open|Problems and Next Steps . . . . . . . . . . . . . . . . . . . . . .|. .<br>44|
|5.11|Experi|mental Record of the Design Iterations<br>. . . . . . . . . . . . . .|. .<br>45|
||5.11.1|How runs are identified . . . . . . . . . . . . . . . . . . . . . . .|. .<br>45|
||5.11.2|Policy architecture . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>45|
||5.11.3|State space<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>46|
||5.11.4|Reward, era 1: the _λ_-_β_ form . . . . . . . . . . . . . . . . . . . .|. .<br>46|
||5.11.5|Reward, era 2: normalisation<br>. . . . . . . . . . . . . . . . . . .|. .<br>48|
||5.11.6|Termination: the bubble . . . . . . . . . . . . . . . . . . . . . .|. .<br>48|
||5.11.7|Additional ablations present in the record<br>. . . . . . . . . . . .|. .<br>48|
|**6**<br>**Con**|**clusio**|**ns and Next Steps**|**51**|
|6.1|Summ|ary of Completed Work . . . . . . . . . . . . . . . . . . . . . . .|. .<br>51|
|6.2|Immed|iate Next Steps<br>. . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>51|



# **List of Figures** 

- 1.1 Framework mechanism. At each step _k_ , the RL agent observes the current state **_s_** _k_ and outputs a proposed target point _a_ = _z_<sup>_∗_</sup> ; the GFDM solver retrieves local neighbours from _Vk_ and computes _u_ ˆ<sup>_∗_</sup> via the PDE-constrained linear system; if accepted, the cloud is updated to _Vk_ +1 and the new state **_s_** _k_ +1 is fed back to the agent. Green dots mark the current walkers positions; blue grey dots are previously visited points; orange and light blue dots mark the initial and boundary conditions respectively. . . . . . . . . . 9 

- 4.1 Average prediction error as a function of the number of neighbours _n_ , with _m_ = 3 Taylor constraints. Error drops sharply from _n_ = 2 to _n_ = 3, then saturates near 2 _×_ 10<sup>_−_3</sup> for _n ≥_ 6, confirming that the underdetermined regime ( _n > m_ ) is optimal. . . . . . . . . . . . . . . . . . . . . . . . . . . . 23 

- 4.2 Error bound verification for _m_ = 3, _n_ = 5, _u_ ( _x, t_ ) = sin( _πx_ ) cos( _πt_ ). **Left:** example point cloud showing 5 neighbours within disk of radius _r_ = 0 _._ 12 around a target point, with effective radius _h_ = 0 _._ 114. **Centre:** true error and bound vs. _h_ for a fixed target with shrinking _r_ , comparing fixed geometry (same directions scaled) and random geometry (fresh sample at each _r_ ); both error curves are parabolic, confirming _O_ ( _h_<sup>2</sup> ) convergence regardless of geometry. **Right:** scatter of true error vs. bound over 80 random target points at fixed _r_ = 0 _._ 1; all points lie below the diagonal, confirming the bound holds in every case. The bound is tight to within a factor of _∼_ 10 for typical geometries. . . . . . . . . . . . . . . . . . . . . . . 25 

- 4.3 Left: weight comparison (our method vs. FD) for the 3-point stencil values agree exactly. Centre: solution snapshot at _t_ = 0 _._ 202. Right: mean error over time; our method vs. FD vs. true solution. The error between our method and FD is at the level of 10<sup>_−_14</sup> , confirming exact recovery. . . . . . 26 

- 4.4 Same layout as fig. 4.3 for the 5-point stencil. The centre weight is essentially zero (the stencil has no self-coupling), consistent with the standard 4th-order FD formula. Error between our method and FD is at the level of 10<sup>_−_13</sup> . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 26 

- 4.5 Left: spatial temporal cloud of 30,000 visited points coloured by pointwise error _|u − u_ true _|_ . The error is uniformly small across the domain. Right: solution slice at _t_ = 0 _._ 0183. . . . . . . . . . . . . . . . . . . . . . . . . . . . 27 

- 4.6 Zoomed view of a representative stencil at point (0 _._ 343 _,_ 0 _._ 1174). The five neighbours (blue squares) are scattered below the target (red circle), with the search box shown in pink. . . . . . . . . . . . . . . . . . . . . . . . . . 28 

5 

_List of Figures_ 

6 

|4.7|Left two panels: total accumulated error and running average error as a<br>function of number of points evaluated, comparing the present method<br>(GFDM, blue) and FD (orange) against the analytical solution.<br>Right<br>two panels: scatter of per-point error vs. condition number of the local **A**<br>matrix and vs. _ℓ_1 norm of the weights. In both cases the present method<br>(blue) clusters systematically below FD (orange), consistent with the error<br>bound (**??**). . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|29|
|---|---|---|
|5.1|Generation 1, fully shared policy. The walkers climb in _t_ but ignore the<br>target entirely: no trajectory turns toward _z_<sup>_∗_</sup>(red star). Over 1_._6_×_10<sup>5</sup><br>timesteps the reached rate fell from0_._70to0_._55and the mean reward from<br>_−_0_._30 to _−_0_._45, so the run was stopped early. Here _N_ = 10 walkers, clip<br>range 0_._2, learning rate 3_×_10<sup>_−_4</sup>.<br>. . . . . . . . . . . . . . . . . . . . . . .|46|
|5.2<br>5.3<br>5.4<br>5.5<br>5.6|Generation 2, one walker at a time, at two horizons. The target is reached<br>in both cases, and over 10<sup>6 </sup>timesteps the reached rate rose from 0_._04 to<br>0_._98 with the error at _z_<sup>_∗_</sup>improving from 1_._14_×_10<sup>_−_3 </sup>to 5_._63_×_10<sup>_−_4</sup>. The<br>trajectories are, however, because the same policy is applied independently<br>to each walker’s local tuple, every walker responds the walkers cannot co-<br>ordinate, and the movements is mostly were dictated by the constraints<br>from the GFDM solver which later (in later generations) were removed. . .<br>The five state definitions, one representative rollout each. Both stages use<br>_t_<sup>_∗_</sup>= 10 ∆_t_, _N_ = 45, _λ_ = 0_._01 and _β_ = 10<sup>4</sup>. Stages 3 and 4 likewise share<br>_N_ = 26 and _β_ = 10<sup>4</sup>. Stage 5 belongs to the normalised-reward era, so its<br>rewards are not comparable with the others, but the trajectory geometry<br>is. More than one factor was changed in the process, so it is not a direct<br>comparison between policy architectures. The reason for these changes is<br>scalability and generalization. Most of them failed in both. . . . . . . . . .<br>_λ_ = 0_._005, _β_ = 100. The reached rate falls to zero; every episode times<br>out. The failure mode of the unnormalised reward. Neither<br>. . . . . . . .<br>Effect of the accuracy weight _β_ at fixed _λ_ = 0_._01.<br>Small _β_ leaves the<br>accuracy term inactive. All the training was done on the same number of<br>episodes here for clear comparison, but as can be seen for _β_ = 10<sup>6</sup>, the<br>policy didn’t converge to an optimised one. . . . . . . . . . . . . . . . . . .<br>A representative run under the normalised reward at_t_<sup>_∗_</sup>= 50 ∆_t_. It worked<br>for small (toy) _t_<sup>_∗_</sup>but as can be seen, it still failed to scale to larger _t_<sup>_∗_</sup>. . .|47<br>47<br>48<br>48<br>49|
|5.7<br>5.8|After convergence.<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>Walker trajectories under the bubble termination criterion at _t_<sup>_∗_</sup>= 10 ∆_t_,<br>_N_ = 50, _R_ = 2. The dashed box is the bubble _BR_(_z_<sup>_∗_</sup>) and the star is the<br>target. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|49<br>49|



# **Chapter 1** 

# **Introduction** 

### **1.1 Motivation** 

Numerical simulation of partial differential equations (PDEs) is a cornerstone of scientific computing, with applications ranging from fluid and solid mechanics to transport phenomena. Classical Eulerian approaches such as finite difference, finite element, and finite volume methods rely on meshing our space-time domain using structured or unstructured meshes. While these methods are well-established and highly accurate, their performance critically depends on the chosen discretisation and mesh structure, often requiring fine grids and small time steps to resolve complex dynamics, which leads to substantial computational cost. 

To mitigate this cost, adaptive strategies such as Adaptive Mesh Refinement (AMR) dynamically allocate resolution to regions of interest[10]. In recent years, AMR has been casted as a sequential decision-making problem with the use of Reinforcement Learning, where the system will start with a coarse grid and start learning where to derefine or refine each cell, demonstrating competitive performance compared to classical heuristics [11, 4]. Despite these advances, such approaches still operate within a predefined mesh structure and do not address the more fundamental question of whether the system can learn the mesh on its own. 

Mesh-free methods provide a more flexible alternative by removing the need for a predefined grid [7]. Rather than discretising the domain with a mesh, these methods operate directly on scattered point clouds, approximating differential operators and function values through local stencils from the chosen neighbours. The Generalised Finite Difference Method (GFDM) constructs derivative approximations at each node by enforcing Taylor consistency constraints over a local neighbourhood [1, 6], and has been successfully applied to a wide range of PDE problems [12]. For function value reconstruction specifically, the same Taylor-moment framework underlies Moving Least Squares (MLS) approximation [8], which fits a local polynomial to neighbouring values and is the foundation of several meshless solvers [5]. RBF-based methods offer an alternative reconstruction strategy with favourable approximation properties on scattered data [3], though they introduce a shape parameter that requires careful tuning. These methods naturally support local adaptivity and handle irregular geometries without remeshing. However, in practice, the placement of evaluation points is still determined by heuristic or user-defined sampling strategies, and reconstruction accuracy is sensitive to the local point distribution. 

7 

_Chapter 1. Introduction_ 

8 

The present work adopts this perspective and proposes a framework for solving PDEs in which point placement in space–time is learned via reinforcement learning. The approach is built on a mesh-free reconstruction environment based on Taylor-consistent local approximations with PDE constraints, closely related to GFDM. This enables a fundamentally different paradigm in which the solver jointly learns both the solution and the discretisation strategy, opening the door to more efficient and adaptive numerical methods. Thus, the project can be divided into two tightly coupled components: 

1. **The reconstruction environment:** Given a set of previously evaluated space– time points and their solution values, compute the solution at a new target point using a local weighted stencil. Where it must be accurate, stable, and fast enough to serve as the step function inside an RL training loop. 

2. **The RL agent:** Given the current cloud of evaluated points and the reconstruction environment, learn a policy that selects the next point to evaluate so as to maximise solution accuracy while minimising the total number of evaluations. This component has not yet been implemented; the work reported here is entirely devoted to component 1. 

_1.1. Motivation_ 

9 

```
Figures/fig_mechanism.pdf
```

Figure 1.1: Framework mechanism. At each step _k_ , the RL agent observes the current state **_s_** _k_ and outputs a proposed target point _a_ = _z_<sup>_∗_</sup> ; the GFDM solver retrieves local neighbours from _Vk_ and computes _u_ ˆ<sup>_∗_</sup> via the PDE-constrained linear system; if accepted, the cloud is updated to _Vk_ +1 and the new state **_s_** _k_ +1 is fed back to the agent. Green dots mark the current walkers positions; blue grey dots are previously visited points; orange and light blue dots mark the initial and boundary conditions respectively. 

# **Chapter 2** 

# **Mathematical Background** 

### **2.1 Problem Setup: Local Linear Prediction** 

Let _u_ : R<sup>2</sup> _→_ R be a smooth scalar field on the space–time domain ( _x, t_ ). Given a target point 



and _n_ neighbouring points _zi_ = ( _xi, ti_ ) with known values _ui_ = _u_ ( _zi_ ), we seek a scalar approximation 



that is, a linear map R<sup>_n_</sup> _→_ R taking _n_ neighbour values to an estimate of the solution at _z_<sup>_∗_</sup> . The weights _wi_ depend only on the geometry of the neighbourhood, i.e. on the offsets 



Throughout this document the prediction error is defined as 



**Remark 2.1.** The weights are a property of the _stencil geometry alone_ . They do not depend on the solution values, except through the linearisation coefficient introduced for nonlinear equations in section 2.5. This is what makes the predictor reusable: once a neighbourhood is fixed, the same **w** applies to any field satisfying the same PDE. 

### **2.2 Taylor Consistency Constraints** 

Expand _u_ ( _zi_ ) about _z_<sup>_∗_</sup> : 



where _Ri_ collects the truncated remainder. Substituting (2.5) into the predictor (2.2) and grouping by derivative, 



10 

_2.2. Taylor Consistency Constraints_ 

11 

Each derivative of _u_ at _z_<sup>_∗_</sup> is an independent quantity, unknown to the predictor. The only way to guarantee _u_ ˆ<sup>_∗_</sup> _≈ u_<sup>_∗_</sup> for _every_ smooth _u_ is therefore to force the coefficient of each unwanted derivative to vanish. This gives the _moment conditions_ 



which state exactly that the predictor reproduces all polynomials of degree _≤ p_ in ( _x, t_ ). Under (2.7), (2.6) collapses to 



which is the identity the error bound of section 2.3 rests on. 

#### **2.2.1 Matrix Formulation** 

Let _m_ be the number of retained Taylor terms and _n_ the number of neighbours. Collecting (2.7) into a linear system gives **Aw** = **b** with **A** _∈_ R<sup>_m×n_</sup> , where each column corresponds to a neighbour and each row to a Taylor term: 



#### **2.2.2 The Three Regimes and the Pseudoinverse** 

**Case 1:** _n > m_ **(more neighbours than terms).** The system is underdetermined with infinitely many exact solutions. This is the regime used throughout this work and the one standard in GFDM. It is also the most stable, because the extra degrees of freedom can be spent minimising _∥_ **w** _∥_ 2, which by section 2.3 directly reduces the error bound. 

**Case 2:** _n_ = _m_ **.** Square system with a unique interpolatory solution when **A** is invertible. Highly sensitive to geometry: if **A** loses rank the problem degenerates and must be treated as in Case 3. 

**Case 3:** _n < m_ **(more terms than neighbours).** Overdetermined. The moment conditions cannot all be satisfied and one must settle for a least-squares fit. Typically unstable for value prediction. 

**The pseudoinverse unifies all three.** Writing the singular value decomposition **A** = _U_ Σ _V_<sup>_⊤_</sup> and **A**<sup>+</sup> = _V_ Σ<sup>+</sup> _U_<sup>_⊤_</sup> , the numerical solution used in the implementation is 



_Chapter 2. Mathematical Background_ 

12 

which returns the exact solution when **A** is invertible, the _minimum-norm_ exact solution when underdetermined, and the _least-squares_ solution minimising _∥_ **Aw** _−_ **b** _∥_ 2 when overdetermined. No case distinction is required in code. 

**Remark 2.2.** The minimum-norm property is not merely computational convenience. In the underdetermined regime it selects, among all stencils reproducing polynomials of degree _≤ p_ , the one with the smallest _∥_ **w** _∥_ 2 and hence, by norm equivalence, a small _∥_ **w** _∥_ 1, which is precisely the factor appearing in the error bound (2.20). 

#### **2.2.3 Unifying Value and Derivative Reconstruction** 

The same matrix **A** governs the approximation of _any_ linear functional _L_ of _u_ at _z_<sup>_∗_</sup> : 



where _pk_ is the monomial of row _k_ . Value reconstruction is the case _L_ = id, giving **b** = (1 _,_ 0 _, . . . ,_ 0)<sup>_⊤_</sup> ; derivatives correspond to different right-hand sides with the _same_ **A** : 







the factor 2 arising because _∂xx_ (∆ _x_<sup>2</sup> ) = 2 while all other monomials of the basis vanish under _∂xx_ at the origin. Same **A** , different **b** , different weights. This is the structural link between the present predictor and GFDM: GFDM uses this machinery to approximate _operators_ , whereas here it is used to approximate the _value_ , which is the case _L_ = id. 

### **2.3 Error Bound** 

We now bound the local reconstruction error. Take _p_ = 1, so the moment conditions annihilate the constant and both first-order terms, and _Ri_ collects everything of order two and higher: 



where ∆ _zi_ = (∆ _xi,_ ∆ _ti_ )<sup>_⊤_</sup> and _H_ is the Hessian of _u_ , 



Let 



be the Euclidean stencil radius, and 



Since _H_ is symmetric, _∥H∥_ 2 _≤∥H∥∞_ = max� _|uxx|_ + _|uxt|, |uxt|_ + _|utt|_ � _≤_ 2 _C_ , so _|Ri| ≤_ 21<sup>_∥H∥_2</sup><sup>_∥_∆</sup><sup>_zi∥_</sup> 2<sup>2</sup><sup>_≤_</sup> <u>12</u><sup>(2</sup><sup>_C_)</sup><sup>_h_2=</sup><sup>_Ch_2</sup><sup>_._</sup> (2.18) 

_2.4. Stability: the Weight Norm and Error Accumulation_ **_TO BE REVIEWED_** 

13 

Applying (2.8) and the triangle inequality, 



which gives the local reconstruction error bound 



with _∥_ **w** _∥_ 1 =<sup>�</sup> _i_<sup>_|wi|_.</sup> 

The bound factorises into two independent contributions: 

- the **geometric factor** _Ch_<sup>2</sup> , which improves as neighbours are placed closer to the target; 

- the **weight factor** _∥_ **w** _∥_ 1, which measures the stability of the stencil: a geometry that produces large weights amplifies the remainder even when _h_ is small. 

These are the two quantities a point-placement strategy can control, and the tension between them tight stencils are accurate but risk becoming ill-conditioned is the reason the placement problem is nontrivial. 

**Remark 2.3** (Two distinct uses of _h_ ) **.** The _h_ of (2.16) is the Euclidean stencil radius and appears only in the error bound. A _separate_ scale is used in chapter 3 to nondimensionalise the rows of **A** before the solve; that scale is chosen for conditioning, not for the bound, and the two should not be conflated. 

**Remark 2.4** (General truncation order) **.** Keeping terms up to order _p_ requires _m_ = <u>(</u> _<u>p</u>_ <u>+1)(2</u> _<u>p</u>_ <u>+2)</u> moment conditions in two variables (one space dimension plus time). The first discarded terms are of order _p_ + 1, so 



where _Cp_ bounds the ( _p_ + 1)-th order derivatives of _u_ near _z_<sup>_∗_</sup> . The system remains underdetermined as long as _n >_<sup><u>(</u></sup><sup>_<u>p</u>_</sup><sup><u>+1)(</u></sup> 2<sup>_<u>p</u>_</sup><sup><u>+2)</u></sup> . **Remark 2.5.** Numerical verification of (2.20) is reported in section 4.2: over 80 randomly sampled targets the true error lies below the bound in every case, with max _i |ei|/_ bound _i_ = 0 _._ 549. 

### **2.4 Stability: the Weight Norm and Error Accumulation TO BE REVIEWED** 

The bound (2.20) is _local_ : it assumes the neighbour values _ui_ are exact. In a space–time rollout this is false after the first level, since each new point is predicted from previously predicted points. The weight norm then plays a second, independent role. 

**Proposition 2.6** (Positivity implies a discrete maximum principle) **.** _The predictor_ (2.2) _satisfies_<sup>�</sup> _i_<sup>_wi_= 1</sup><sup>_byconstruction.Ifinaddition_</sup> 



_then ∥_ **w** _∥_ 1 = 1 _and u_ ˆ<sup>_∗_</sup> _is a convex combination of the neighbour values, so_ 



_Chapter 2. Mathematical Background_ 

14 

_Proof._ Immediate from<sup>�</sup> _i_<sup>_wi_=1and</sup><sup>_wi≥_0:aconvexcombinationofafiniteset</sup> lies within its convex hull, which in R is [min _i ui,_ max _i ui_ ]. Positivity also gives _∥_ **w** _∥_ 1 = � _i_<sup>_|wi|_= �</sup> _i_<sup>_wi_= 1.</sup> 

**Corollary 2.7** (Error accumulation over prediction levels) **.** _Let E_<sup>(</sup><sup>_k_)</sup> _denote the accumulated error after k successive reconstructions, each using previously predicted values, and let τ bound the local truncation error_ (2.20) _. Since u_ ˆ<sup>_∗_</sup> =<sup>�</sup> _i_<sup>_wiuiis linear in the neighbour_</sup> _values,_ 



_Writing A_ = _∥_ **w** _∥_ 1 _for the amplification factor,_ 



Condition (2.22) is therefore not a convenience but the dividing line between _linear_ and _geometric_ error growth in the number of prediction levels. A stencil with _∥_ **w** _∥_ 1 = 1 _._ 2 is indistinguishable from one with _∥_ **w** _∥_ 1 = 1 _._ 0 over a handful of levels, but amplifies by a factor of 1 _._ 2<sup>50</sup> _≈_ 9100 over fifty. This is the mechanism by which a rollout that is accurate over short horizons degrades over long ones. 

**Remark 2.8** (Conditioning does not detect instability) **.** cond( **A** ) and _∥_ **w** _∥_ 1 are independent stencil properties, and a threshold on the former does not control the latter. For two geometries realisable on the same space–time grid, a symmetric front stencil gives cond( **A** ) = 4 _._ 64 with _∥_ **w** _∥_ 1 = 1 _._ 000 and all weights positive, whereas a single-track zigzag stencil gives cond( **A** ) = 5 _._ 66 with _∥_ **w** _∥_ 1 = 2 _._ 13 and min _i wi_ = _−_ 0 _._ 30. Both pass a threshold test cond( **A** ) _<_ 10<sup>4</sup> by three orders of magnitude, yet by theorem 2.7 the second amplifies error by more than a factor of two per level. Any admissibility policy intended to control accumulated error must test **w** directly. 

This proposition is the general form of a familiar result: for the three-point stencil on a regular grid it reduces exactly to the CFL condition, as shown in section 2.6. 

### **2.5 Incorporating the PDE as a Constraint** 

The moment conditions (2.7) are PDE-agnostic: they guarantee polynomial reproduction, but treat every partial derivative of _u_ as an independent unknown regardless of what equation _u_ satisfies. When _u_ obeys a known PDE the derivatives are _not_ independent, and exploiting that linkage both reduces the number of constraints required and makes the resulting stencil physically informed. 

#### **2.5.1 Case 1: Pure Diffusion (** _ut_ = _αuxx_ **)** 

Without PDE knowledge, the expansion (2.6) contains five independent derivatives at second order _ux_ , _ut_ , _uxx_ , _uxt_ , _utt_ which together with constant reproduction requires six 

_2.5. Incorporating the PDE as a Constraint_ 

15 

constraints. Now impose _ut_ = _αuxx_ and substitute: 



Only _two_ independent derivatives remain. Setting their coefficients to zero gives 



so the constraint matrix is **A** _∈_ R<sup>3</sup><sup>_×n_</sup> : 



**Remark 2.9** (Interpretation via exact monomials) **.** Rows (2.28)–(2.30) are precisely the moment conditions that make the predictor exact for the three lowest polynomial solutions of the heat equation, 



each of which satisfies _ut_ = _αuxx_ identically. The PDE substitution is therefore not an extra assumption: it is the statement that the predictor should be exact on the PDE’s own polynomial solutions rather than on arbitrary polynomials. 

**2.5.2 Case 2: Advection–Diffusion (** _ut_ + _c ux_ = _αuxx_ **)** 

For advection–diffusion the PDE couples _ut_ to _both ux_ and _uxx_ . Substituting _ut_ = _αuxx − c ux_ and grouping, 



Again two independent derivatives remain, giving 



with _∥_ **w** _∥_ 1 no larger in any case. The size of the correction scales with the stencil aspect ratio _c_ ∆ _ti/_ ∆ _xi_ , so it is pronounced for near-isotropic stencils and small for the strongly anisotropic stencils (∆ _ti ≪_ ∆ _xi_ ) arising on a diffusive grid. For pure diffusion _c_ = 0 the two forms coincide. 

_Chapter 2. Mathematical Background_ 

16 

The full constraint matrix, in the form currently implemented, is 



**Remark 2.10** (Nonlinear equations) **.** For a nonlinear equation such as Burgers’, _ut_ + _u ux_ = _αuxx_ , the coefficient _c_ becomes solution-dependent. Since _u_ ( _z_<sup>_∗_</sup> ) is precisely the unknown, _c_ is frozen at a local estimate computed from the neighbourhood, 



and substituted into (2.36). This is a single Picard iteration: the equation is linearised locally at each target point using the available data, and the constraint matrix is then assembled exactly as in the linear case. The incurred error is of the order of the variation of _u_ across the stencil, and therefore vanishes with _h_ at the same rate as the truncation error. 

#### **2.5.3 Substitution versus Augmentation** 

There are two distinct ways to impose the PDE, and they behave very differently. 

**Augmentation.** Retain the full Taylor system and _append_ a PDE row: 



**Substitution.** Eliminate _ut_ from the expansion first, so that the _ut_ row and the<sup><u>1</u></sup> 2<sup>∆</sup><sup>_x_</sup> _i_<sup>2</sup> row _merge_ into the single row (2.30), and the system shrinks from R<sup>6</sup><sup>_×n_</sup> to R<sup>3</sup><sup>_×n_</sup> . This is the construction of sections 2.5.1 and 2.5.2 and the one used throughout. 

The distinction matters because of the minimum-norm property of (2.9). Augmentation adds a constraint to an already underdetermined problem; since 



appending rows can only _increase ∥_ **w** _∥_ 2, and with it _∥_ **w** _∥_ 1 loosening the bound (2.20) even though the stencil is more physically informed. Substitution removes rows instead, and so moves in the opposite direction. 

The effect is large. For _n_ = 5 neighbours at radius _r_ = 0 _._ 05 on an exact heat solution with _α_ = 0 _._ 1: 

|Formulation|_∥_**w**_∥_1|cond(**A**)|_|e|_|
|---|---|---|---|
|Taylor only, no PDE|1_._443|1_._0_×_10<sup>2</sup><br>6_._35|_×_10<sup>_−_3</sup>|
|PDE appended (augmentation)|9_._482|1_._5_×_10<sup>4</sup><br>3_._39|_×_10<sup>_−_4</sup>|
|PDE substituted|1_._000|9_._0_×_10<sup>2</sup><br>5_._23|_×_10<sup>_−_6</sup>|



Substitution improves all three quantities simultaneously: it lowers _∥_ **w** _∥_ 1 _below_ the PDEagnostic value, attains _∥_ **w** _∥_ 1 = 1 exactly the positivity regime of theorem 2.6 and reduces the error by three orders of magnitude relative to the unconstrained system and by a further factor of 65 relative to augmentation. 

_2.6. Worked Example: Recovering the Explicit Heat Scheme_ 

17 

**Remark 2.11.** A further degeneracy makes augmentation doubly unattractive. If the pure ∆ _ti_ row is already present, appending a PDE row of the form ∆ _ti − α_ ∆ _x_<sup>2</sup> _i_<sup>spans</sup> the same row space as appending the plain ∆ _x_<sup>2</sup> _i_<sup>row:the two constraint sets are identical</sup> and produce identical weights. In that configuration the PDE contributes nothing that a further Taylor term would not. The PDE only does genuine work when it _replaces_ rows. 

#### **2.5.4 Reduction in Constraint Count** 

Substitution also changes how the cost of higher-order accuracy scales. Without the PDE, order _p_ requires all monomials ∆ _x_<sup>_k_</sup> _i_<sup>∆</sup><sup>_tℓ_</sup> _i_<sup>with</sup><sup>_k_+</sup><sup>_ℓ≤p_,i.e.</sup> 



With the PDE substituted, every time derivative is expressed through spatial ones, so the independent basis reduces to powers of the spatial coordinate alone (or of the characteristic coordinate _ξ_ , by **??** ): 





The present implementation uses _p_ = 2, hence three rows. Reaching _O_ ( _h_<sup>4</sup> ) therefore requires four rows with the PDE rather than ten without it and, since the system must remain underdetermined ( _n > m_ ), five neighbours rather than eleven. This reduction is the principal practical benefit of the PDE-informed formulation, and it compounds with the _∥_ **w** _∥_ 1 advantage of section 2.5.3. 

### **2.6 Worked Example: Recovering the Explicit Heat Scheme** 

As a consistency check, we recover the classical FTCS scheme as a special case. Take the heat equation _ut_ = _αuxx_ and reconstruct _u_ ( _x_<sup>_∗_</sup> _, t_<sup>_∗_</sup> ) from three values one time level below: 



The constraints (2.28)–(2.30) become, using<sup>�</sup> _i_<sup>_wi_∆</sup><sup>_xi_= ∆</sup><sup>_x_(</sup><sup>_w_3</sup><sup>_−w_1),�</sup> _i_<sup>_wi_∆</sup><sup>_ti_=</sup><sup>_−_∆</sup><sup>_t_</sup> and<sup>�</sup> _i_<sup>_wi_∆</sup><sup>_x_</sup> _i_<sup>2= ∆</sup><sup>_x_2(</sup><sup>_w_1+</sup><sup>_w_3):</sup> 





Hence 



_Chapter 2. Mathematical Background_ 

18 

and the predictor reads 



the classical forward-Euler (FTCS) scheme for _ut_ = _αuxx_ , recovered without ever being assumed. 

**Stability.** Applying theorem 2.6 to this stencil, _w_ 1 = _w_ 3 _>_ 0 always, so positivity reduces to _w_ 2 _≥_ 0: 



which is exactly the CFL condition for the explicit heat scheme. The general positivity criterion (2.22) is therefore the correct generalisation of CFL to unstructured space–time stencils: on a regular grid it collapses to the familiar inequality, and off it, it is the condition that keeps _∥_ **w** _∥_ 1 = 1 and the accumulation (2.25) linear. 

For a five-point symmetric stencil with the same PDE constraint the method recovers the standard fourth-order scheme; this is verified numerically in section 4.3.2. 

# **Chapter 3** 

# **Reconstruction Environment** 

### **3.1 Overview** 

The reconstruction environment is defined as follows: given a growing cloud of evaluated space time points (i.e. neighbours), can it compute the solution at a new query point (i.e. the target point)? It will eventually serve as the step function for the RL agent, but is already fully operational as a standalone solver. The design follows a space time formulation: both _x_ and _t_ are treated as unstructured dimensions. Time is not marched in regular layers; instead, points are added to the cloud. Also, it is worth noting that the following notes take the diffusion advection equation as an example for the algorithm and later the numerical results. 

### **3.2 Algorithm: Space–Time GFDM Rollout** 

**Remark 3.1.** The neighbour search box is _normalised_ : the spatial and temporal extents are scaled separately because ∆ _x_ and ∆ _t_ have different natural sizes. The box is expanded geometrically until _n_ neighbours are found or a maximum scale is exceeded. **Remark 3.2.** The use of FD in the background is a simplification at this stage. It is used for comparison and candidate choosing. It means the method is not fully mesh-free yet. 

19 

_Chapter 3. Reconstruction Environment_ 

20 

**Algorithm 1** Space–Time GFDM Rollout <u>(current</u> implementation) 

- 1: **Input:** PDE parameters ( _α, c_ ); reference grid ( _x_ FD _, t_ FD); stencil size _n_ ; maximum number of accepted points _N_ max. 

- 2: **Initialise:** evaluate the initial condition at all points ( _xi,_ 0) and insert them into the visited set. 

- 3: Insert boundary-condition points (0 _, tj,_ 0) and (1 _, tj,_ 0) for all reference times _tj_ . 

- 4: Build an initial "candidate" set from reference-grid points in a local forward box above the initial condition where the . 

- 5: **while** candidate set non-empty and number of accepted interior points _< N_ max **do** 6: Sample randomly a candidate target point from the candidate set (will be replaced with RL later). 

- 7: **if** _z_<sup>_∗_</sup> is too close to an already visited point **then** 

- 8: reject and continue 

- 9: **might remove this** 

- 10: **end if** 

- 11: Query previously visited points with _ti < t_<sup>_∗_</sup> using an expanding search in normalised space time coordinates (this should work for any time later). 

- 12: **if** fewer than _n_ admissible neighbours are found (max box size) **then** 13: reject and continue 

- 14: **end if** 

- 15: Form the offsets ∆ _xi_ = _xi − x_<sup>_∗_</sup> and ∆ _ti_ = _ti − t_<sup>_∗_</sup> . 

- 16: Assemble the PDE-informed constraint matrix _A_ and right-hand side _b_ . 

- 17: Solve for the minimum-norm weight vector _w_ . 

- 18: **if** _A_ is ill-conditioned or _w_ fails the weight admissibility tests **then** 

- 19: reject and continue 

- 20: **end if** 

- 21: Compute the predicted value _u_ ˆ<sup>_∗_</sup> =<sup>�</sup><sup>_n_</sup> _i_ =1<sup>_wiui_.</sup> 

- 22: Spawn new forward candidate points from a local box around _z_<sup>_∗_</sup> . 

- 23: **end while** 

- 24: **Output:** visited space–time cloud with predicted solution values. 

_3.3. Constraint Matrix Choices_ 

21 

### **3.3 Constraint Matrix Choices** 

During implementation, it was noticed that weight construction from the matrix is not sufficient for a stable rollout. Thus, we define two additional constraints: 

1. Geometric conditions 

2. weight conditions 

Thus, the local predictor is determined not only by the choice of rows in _A_ , but also by a stencil acceptance policy. Such conditions will help during the implementation of the RL part, as they enable the agent to learn which neighbours to choose. 

#### **3.3.1 Geometric admissibility of the stencil** 

Let _z_<sup>_∗_</sup> = ( _x_<sup>_∗_</sup> _, t_<sup>_∗_</sup> ) be a target point, and let 



For now, the rollou only takes neighbours from the past time, i.e. 



The local reconstruction is attempted only if _N_ ( _z_<sup>_∗_</sup> ) satisfies a geometric criterion. It is worth noting that the following constraints make the method less robust and very sensitive to the geometrical structure of the stencil. This is why other methods like Radial Basis Functions-FD and Generalized Moving Least Squares are yet to be discussed and compared to this one. 

Define the spatial and temporal local scales 



The stencil is declared geometrically admissible if: 

**Two-sided spatial coverage.** For interior reconstructions, the neighbour set must contain points on both sides of the target in the spatial direction: 



This excludes one-sided interior stencils, which behave as extrapolation, and we noticed that those with such geometries perform poorly. Please note that 3 other constraints were tested, related to proximity (which will be later taken care of with RL), the distance between neighbours in the spatial dimension, and the condition number of the Gram Matrix of the set _dxi_ and _dti_ . It is worth noting that all of them were relaxed and didn’t affect the error of our rollout, thus, they were removed. 

#### **3.3.2 Weight admissibility and stability constraints** 

Given an admissible stencil _N_ ( _z_<sup>_∗_</sup> ) _∈A_ geom, the reconstruction weights are computed from a PDE-informed constrained system. For the advection–diffusion equation 



_Chapter 3. Reconstruction Environment_ 

22 

the implementation uses the normalised matrix 



Thus the weight vector _w ∈_ R<sup>_n_</sup> is defined by the least-squares/minimum-norm solution _w_ = arg _w_ min˜ _∈_ R<sup>_n ∥w_˜</sup><sup>_∥_2</sup> subject to _A_ ( _N_ ) ˜ _w ≈ b,_ 

which numerically is computed through 



Since _A ∈_ R<sup>3</sup><sup>_×n_</sup> and the implementation uses _n_ = 5, this is an underdetermined system with a minimum-norm solution. 

The resulting weight vector is accepted only if it satisfies the following stability constraints. 

**Partition of unity.** The constant-reproduction constraint is rechecked numerically by requiring 



This guarantees that the reconstruction remains a consistent value predictor after the numerical solve. Removing it didn’t affect the number of points taken; however, it was kept as a sanity check, and it is computationally cheap 

**No dominant coefficient.** To prevent the local predictor from collapsing onto a single neighbour, the largest weight magnitude is required to satisfy 



where in the implementation 



For _n_ = 5, this gives the explicit bound 



This criterion suppresses highly localised weight patterns, which in practice are associated with unstable extrapolatory behaviour. 

**Lower bound on negative weights.** The weight vector is further required to satisfy 



This does not enforce positivity, but excludes excessively negative coefficients, which tend to produce oscillatory cancellation and error amplification. 

for which the computed solution _w_ survive the mentioned constraints. The predicted value is then 



# **Chapter 4** 

# **Numerical Experiments** 

### **4.1 Exp 1: Stencil Accuracy vs. # of Neighbours 4.1.1 Setup** 

We fix _m_ = 3 Taylor terms (constant, ∆ _x_ , ∆ _t_ ) and vary the number of neighbours _n ∈{_ 2 _,_ 3 _,_ 6 _,_ 10 _}_ . For each _n_ , we draw neighbours uniformly at random in a disk of radius _r_ = 0 _._ 1 around a fixed target, compute weights via the pseudoinverse, and measure the average prediction error against the true solution _u_ ( _x, t_ ) = sin( _πx_ ) cos( _πt_ ) over 100 random targets. 

#### **4.1.2 Results** 



<!-- Start of picture text -->
Error vs Number of Neighbours (m = 3 Taylor terms)<br>0.025 | === Determined (n = m)<br>' —* Aug prediction error<br>+5 0020 |<br>§ 0015 H<br>&H\<br>©0.010<br>= H<br>0.005 '<br>2 3 Numberof neighboursé (n) 10<br><!-- End of picture text -->

Figure 4.1: Average prediction error as a function of the number of neighbours _n_ , with _m_ = 3 Taylor constraints. Error drops sharply from _n_ = 2 to _n_ = 3, then saturates near 2 _×_ 10<sup>_−_3</sup> for _n ≥_ 6, confirming that the underdetermined regime ( _n > m_ ) is optimal. 

#### **4.1.3 Discussion** 

Following the empirical observation of [2], a ratio of _n_ = 2 _m_ neighbours to Taylor constraints is generally sufficient; beyond this point the minimum-norm weights stabilise and additional neighbours bring negligible accuracy gain, a trend confirmed by Figure 4.1 

23 

_Chapter_ _<u>4.</u> Numerical Experiments_ 

24 

### **4.2 Experiment 2: Error Bound Verification** 

We verify the inequality ( **??** ) numerically. For _m_ = 3, _n_ = 5 and the test function _u_ ( _x, t_ ) = sin( _πx_ ) cos( _πt_ ) (so _C_ = _π_<sup>2</sup> _|_ sin( _πx_<sup>_∗_</sup> ) cos( _πt_<sup>_∗_</sup> ) _|_ ), it is worth mentioning that no PDE constraints were added to the matrix _A_ : 

- **Fixed target, shrinking** _h_ : both the true error and the bound scale as _O_ ( _h_<sup>2</sup> ), confirming the convergence rate. 

- **Random targets at fixed** _r_ = 0 _._ 1: over 80 random target points, the true error lies below the bound in all cases. 

The bound is tight to within a factor of _∼_ 10 for typical geometries. 

### **4.3 Experiment 3: Recovery of Standard FD Stencils** 

#### **4.3.1 2nd-order (FTCS) stencil** 

We try to verify the theoretical results obtained in ( **??** ) with _n_ = 3 neighbours on a regular grid, the recovered weights match the classical FTCS weights to machine precision. Weight comparison is shown in fig. 4.3. 

#### **4.3.2 4th-order stencil** 

With _n_ = 5 neighbours, the recovered weights match the standard 4th-order FD coefficients to machine precision (fig. 4.4). At boundaries, the stencil is skewed: all five neighbours are taken on one side, maintaining 4th-order accuracy without ghost points. 

_<u>4.3.</u> Experiment 3: Recovery of Standard FD Stencils_ 

25 

```
Figures/error_prop.png
```

Figure 4.2: Error bound verification for _m_ = 3, _n_ = 5, _u_ ( _x, t_ ) = sin( _πx_ ) cos( _πt_ ). **Left:** example point cloud showing 5 neighbours within disk of radius _r_ = 0 _._ 12 around a target point, with effective radius _h_ = 0 _._ 114. 

**Centre:** true error and bound vs. _h_ for a fixed target with shrinking _r_ , comparing fixed geometry (same directions scaled) and random geometry (fresh sample at each _r_ ); both error curves are parabolic, confirming _O_ ( _h_<sup>2</sup> ) convergence regardless of geometry. **Right:** scatter of true error vs. bound over 80 random target points at fixed _r_ = 0 _._ 1; all points lie below the diagonal, confirming the bound holds in every case. The bound is tight to within a factor of _∼_ 10 for typical geometries. 

_Chapter_ _<u>4.</u> Numerical Experiments_ 

26 



<!-- Start of picture text -->
ant re ted tc atoat<br>Geo ——_ =<br>in / \ fe<br>\<br><!-- End of picture text -->

Figure 4.3: Left: weight comparison (our method vs. FD) for the 3-point stencil values agree exactly. Centre: solution snapshot at _t_ = 0 _._ 202. Right: mean error over time; our method vs. FD vs. true solution. The error between our method and FD is at the level of 10<sup>_−_14</sup> , confirming exact recovery. 



<!-- Start of picture text -->
chk at ne a ett<br>—s —— —<br>i i: :,<br><!-- End of picture text -->

Figure 4.4: Same layout as fig. 4.3 for the 5-point stencil. The centre weight is essentially zero (the stencil has no self-coupling), consistent with the standard 4th-order FD formula. Error between our method and FD is at the level of 10<sup>_−_13</sup> . 

### **4.4 Experiment 4: Full Space–Time Rollout** 

#### **4.4.1 Setup** 

We run section 3.2 on the advection–diffusion equation (3.1) using the constraint matrix (3.3.2). A fine FD grid serves both as the reference solution and as the pool of candidate evaluation locations. The run produces 30,000 solution points, evaluated against the true analytical solution. 

_<u>4.4.</u> Experiment_ _<u>4:</u> Full Space–Time Rollout_ 

27 

|Metric|Value|
|---|---|
|Points computed|30,000|
|Mean error (vs. true)|3_._15_×_10<sup>_−_4</sup>|
|Max error (vs. true)|2_._79_×_10<sup>_−_3</sup>|
|Maximum time reached|_t_max = 0_._223|
|Total attempts|133,722|



Table 4.1: Full rollout performance on the advection–diffusion equation, evaluated against the analytical solution. 



<!-- Start of picture text -->
(iT, RD THT OST FOOT aT | WAL FOP ABST T LT NTH TaD)<br>7<br>> \<br>}<br><!-- End of picture text -->

Figure 4.5: Left: spatial temporal cloud of 30,000 visited points coloured by pointwise error _|u − u_ true _|_ . The error is uniformly small across the domain. Right: solution slice at _t_ = 0 _._ 0183. 

#### **4.4.2 Results** 

Out of 133,722 total attempts, 30,000 points were successfully computed. The rejection breakdown is as follows: 

|Rejection reason|Count|Fraction|
|---|---|---|
|No neighbours found|10|0.0%|
|Geometry (ill-conditioned **A**)|17,776|13.3%|
|Condition number threshold|46,876|35.1%|
|Weight norm threshold|39,060|29.2%|



Table 4.2: Rejection breakdown for the full rollout. The dominant failure modes are poor conditioning of the local system (35%) and large weight norms (29%), both of which are direct manifestations of the error bound (2.3): large cond( **A** ) and large _∥w∥_ 1 indicate stencils that would amplify the reconstruction error. 

#### **4.4.3 Discussion** 

The dominant failure modes conditioning and weight norm rejections are not arbitrary numerical thresholds. They are direct consequences of the error bound (2.20): the bound 

_Chapter_ _<u>4.</u> Numerical Experiments_ 

28 



<!-- Start of picture text -->
I<br><!-- End of picture text -->

Figure 4.6: Zoomed view of a representative stencil at point (0 _._ 343 _,_ 0 _._ 1174). The five neighbours (blue squares) are scattered below the target (red circle), with the search box shown in pink. 

predicts that large _∥w∥_ 1 amplifies the remainder _Ch_<sup>2</sup> , so rejecting high weight-norm stencils is a principled quality control step, not a heuristic filter. The fact that 77,936 out of 133,722 attempts (58%) were rejected on these grounds points to a clear direction for improvement: the current random candidate selection wastes a large fraction of attempts on geometrically poor stencils. This is precisely the gap the RL agent is intended to fill by learning to select candidates that are likely to produce well-conditioned stencils with small weight norms, the agent can dramatically reduce the rejection rate and improve wall time. The 1499 s wall time for 30,000 points is a known bottleneck and will be addressed by replacing the expanding-box neighbour search with a _k_ -d tree spatial index. 

_<u>4.4.</u> Experiment_ _<u>4:</u> Full Space–Time Rollout_ 

29 

```
WorkshopSubmission/Figures/Figure5.png5.png
```

Figure 4.7: Left two panels: total accumulated error and running average error as a function of number of points evaluated, comparing the present method (GFDM, blue) and FD (orange) against the analytical solution. Right two panels: scatter of per-point error vs. condition number of the local **A** matrix and vs. _ℓ_ 1 norm of the weights. In both cases the present method (blue) clusters systematically below FD (orange), consistent with the error bound ( **??** ). 

# **Chapter 5** 

# **Reinforcement Learning Formulation** 

This chapter documents the reinforcement learning component of the framework. Unlike the preceding chapters, which present a settled construction, the RL formulation has passed through a substantial number of revisions, and several of them failed in ways that were informative. The chapter is therefore written as a record of that process: each component of the problem including state, action, reward, termination, policy architecture, and training procedure is presented together with the versions that preceded it and the reason each was abandoned. 

### **5.1 Motivation for Learned Point Placement** 

The reconstruction environment of chapter 3 is fully operational as a standalone solver, but its candidate selection is purely random: a target point is drawn uniformly from a reference grid and accepted only if it passes the geometric and weight admissibility tests. As table 4.2 shows, this is wasteful; a large majority of attempts are rejected, we got a rejection rate of more than 60 %, but it was only used to test whether the results are achievable if we add RL to them. But waste is not the interesting problem. _Uninformedness_ is. 

Random selection is blind to the causal structure of the PDE. For any target _z_<sup>_∗_</sup> = ( _x_<sup>_∗_</sup> _, t_<sup>_∗_</sup> ), the accuracy of the reconstruction depends on the quality of the support structure built below it in space-time. A set of evaluation points respecting the domain of dependence of the equation produces well-conditioned stencils and accurate predictions; a set that ignores it does not, however many points are evaluated. 

This motivates the central question of the RL component: 

_Given a target point z_<sup>_∗_</sup> _, can an agent learn, from the terminal prediction error alone, an efficient strategy for placing intermediate evaluation points in spacetime domain?_ 

Three framings of the answer’s value were considered during the work, and it is worth separating them because they demand different evidence. 

**(a) An on-demand integrator.** The user specifies where the solution is wanted, ( _x_<sup>_∗_</sup> _, t_<sup>_∗_</sup> ), and the policy determines how to get there efficiently. This is the framing that 

30 

_5.2. Problem Setup_ 

31 

motivates conditioning the policy on the target and training over a schedule of targets, so that a single trained policy serves any query point rather than one, in other words, it has to generalize over any query point. 

**(b) Discovery of the physics.** If the learned point clouds reproduce the domain of dependence of the equation, the agent has recovered the causal structure of the PDE from accuracy feedback alone. For pure advection the support should collapse toward the characteristic _x − ct_ = const; for pure diffusion it should fan out with width growing as ~~�~~ _α_ ( _t_<sup>_∗_</sup> _− t_ ); for advection-diffusion it should interpolate between these, governed by the Péclet number. The agent is told none of this. 

**(c) A usability layer for GFDM.** GFDM is not widely used in part because obtaining low error requires satisfying a set of geometric and weight conditions that are awkward to arrange by hand. Under this framing, the learned policy is the component that makes the method usable: it supplies stencils that satisfy the constraints by construction. This framing has the most directly measurable success criterion, the rejection breakdown of table 4.2, and the cheapest baseline, namely the random policy already implemented. 

These are not exclusive, and the work has been guided by all three. Framing (c) is the one currently best supported by results; framing (b) is the most scientifically interesting. 

### **5.2 Problem Setup** 

A target _z_<sup>_∗_</sup> = ( _x_<sup>_∗_</sup> _, t_<sup>_∗_</sup> ) is fixed on the reference grid. A set of _N walkers_ 



is initialised on the initial condition, with _{xi}_ spread over [0 _,_ 1]. Each walker carries a solution value _u_<sup>(</sup> _i_<sup>_k_)</sup> obtained from the GFDM reconstruction of chapter 3 at its current position. 

Separately, the environment maintains a growing _visited list_ 



containing every evaluated space-time point: the full initial condition, the BC at all reference times, and every accepted GFDM solve. The visited list is the data structure used for neighbour search. It is _decoupled from the agent’s observation_ : it grows without bound while the observation stays a fixed-size vector, and the agent never sees it directly. The walkers can be thought of as playing a game where through the help of each other, they reach the _z_<sup>_∗_</sup> in an accurate manner, while the visited list _V_ can be thought of as the trace of the walkers trying to reach the target and win the game. 

At each step the agent selects one walker and one displacement. The proposed position is checked against domain bounds and against _V_<sup>(</sup><sup>_k_)</sup> for collision; if it survives, a GFDM solve is attempted at the new location using causal neighbours ( _tj ≤ t_ new) drawn from _V_<sup>(</sup><sup>_k_)</sup> , the condition on _tj_ will later be relaxed for more flexibility. If the solve succeeds, the point is appended to _V_<sup>(</sup><sup>_k_)</sup> and the walker moves; otherwise the walker stays, and the step is recorded as a rejection. 

_Chapter 5. Reinforcement Learning Formulation_ 

32 

**Remark 5.1** (Rejected moves leave the state unchanged) **.** If a move is rejected for any reason, the walker does not move, no point is added, and the agent’s observation is _identical_ to what it was before the action. This apparently innocuous property turns out to be the source of a serious failure mode; see section 5.5. 

### **5.3 The Markov Decision Process** 

The problem is cast as a finite-horizon MDP _⟨S, A, R, γ⟩_ , together with a choice of policy parameterisation. 

#### **5.3.1 Discount Factor** 

We take 



The reasoning is that the return 



with _γ <_ 1 would state that points evaluated early in a simulation are worth more than points evaluated late, which is not a preference we hold: the cost of an evaluation is the same wherever it occurs, and the accuracy at _z_<sup>_∗_</sup> is the same quantity regardless of when the contributing points were placed. Also, in theory, for episodic tasks with guaranteed termination, _γ_ = 1 is admissible. 

**What was tried.** _γ_ = 0 _._ 99 was tested and failed to converge; _γ_ = 1 was retained. In the terminal-reward regime the return reduces to 



so every step of an episode receives the same return, and the credit-assignment burden falls entirely on the value function. 

**Remark 5.2.** _γ_ = 1 has a second consequence exploited in section 5.3.6: the potentialbased shaping term reduces to the exact difference _ϕ_ ( _s_<sup>_′_</sup> ) _− ϕ_ ( _s_ ), so the policy-invariance guarantee holds without a discount correction. 

#### **5.3.2 State Space** 

**Version 1: absolute coordinates with solution values.** The first formulation took the state to be all walker coordinates and values together with the target: 



This was used for the initial toy problem. A difficulty was identified at the time and recorded: the two appended numbers ( _x_<sup>_∗_</sup> _, t_<sup>_∗_</sup> ) are raw coordinates, e.g. (0 _._ 05 _,_ 0 _._ 1), and carry no information about the discretisation scale the agent is operating at. Nothing in (0 _._ 05 _,_ 0 _._ 1) tells the policy whether the target is five time steps away or five hundred, especially because the actions space, that is discussed in the next section shows that the actions are not only decoded, but also they are relative to the step size. 

_5.3. The Markov Decision Process_ 

33 

**Version 2: relative coordinates in grid units (current).** The state was rewritten so that every entry is a displacement measured in grid cells: 



Two changes are involved. 

First, _relative grid units_ . This directly addresses the scale problem: a walker five cells below the target is described by the same number regardless of the absolute value of ∆ _t_ , so a policy trained at one discretisation transfers to another. It is also the representation under which a scheduler over targets makes sense, since a walker at _t_ = 5∆ _t_ with _t_<sup>_∗_</sup> = 10∆ _t_ and a walker at _t_ = 0 with _t_<sup>_∗_</sup> = 5∆ _t_ produce identical relative entries. 

Second, _the solution values ui were dropped_ . This followed from the generalisation argument rather than being an independent decision: the intention was that the policy learn placement from the terminal reward alone, and that the values which are specific to the field being solved would not assist generalisation across targets. It should be recorded this idea might be reversed later and reversed if the framework is extended to randomised initial conditions, where the same ( _x_<sup>_∗_</sup> _, t_<sup>_∗_</sup> ) with different fields would demand different point clouds (not now). 

**What was tried and rejected.** 

- **Omitting** _t_<sup>_∗_</sup> **and** _x_<sup>_∗_</sup> **from the state.** Tested. Without _z_<sup>_∗_</sup> coordinates the policy cannot condition on the horizon and cannot serve a schedule of targets; performance on generalisation was worse. _t_<sup>_∗_</sup> was retained, and _x_<sup>_∗_</sup> was also added to it. 

- **Normalising by** _t_<sup>_∗_</sup> **(fractional progress).** Proposed on the grounds that telling the agent “you are 50% of the way” would encourage a scale-free policy transferable across horizons. Rejected on the following argument. 

coverage, conditioning, collision, all live at _cell_ resolution and do not rescale with _t_<sup>_∗_</sup> . Under fractional coordinates the statement “I am one cell from the target” becomes 0 _._ 02 at _t_<sup>_∗_</sup> = 50∆ _t_ and 0 _._ 1 at _t_<sup>_∗_</sup> = 10∆ _t_ ; the agent is made blind precisely where the problem is not scale-free. A possible synthesis, not yet tested, is to supply both channels: cell-resolution offsets for the near field and fractional coordinates for the global picture. 

#### **5.3.3 Action Space** 

An action selects a walker _i_ and a discrete displacement ( _δx, δt_ ) measured in grid cells. 

**Version 1 toy set.** The initial set, intended only for testing the machinery, was 



**Version 2 expanded displacements.** This was widened to 



giving 45 displacements per walker, on the reasoning that a larger repertoire would let the agent reposition freely. 

_Chapter 5. Reinforcement Learning Formulation_ 

34 

**Version 3 removal of** _δt_ = 0 **.** A clear failure was observed: roughly half of all actions were spent on displacements with _δt_ = 0. Because walkers advance monotonically in time and the visited list already contains their own trail, a move at fixed _t_ lands almost always on an occupied cell, so these actions produced collision rejections at a very high rate and the agent made no training progress. Since choosing which point to evaluate is the policy’s job, _δt_ = 0 was removed outright. The action set shrank by roughly half and training improved; this is theoratically, this works because the policy has also to choose which walker to move, and thus it has the option of not moving a particle through not choosing it. 

A consequence was accepted knowingly and is recorded here: with _δt_ = 0 removed, _a walker can no longer move laterally without also advancing in time_ . There is no repositioning at a fixed time level. Lateral coverage of a time level must therefore come from having several walkers at different _x_ , not from any one walker spreading out. 

**Version 4 reduction to** _δt ∈{_ 1 _,_ 2 _}_ **.** The set was narrowed to 



This is a deliberate methodological choice rather than a claim that 5 displacements suffice: the action space is kept as small as possible so that convergence can be established at all, with the intention of widening it once a stable training regime exists. The same reasoning governs the walker count (section 5.7). Displacements _|δx| ≥_ 2 have not yet been tested. The total action space is the product of walker choice and displacement, with _|A_ total _|_ = _N · |A|_ ; how this product is represented is the subject of section 5.4. 

#### **5.3.4 Termination** 

**Version 1: exact arrival.** An episode terminated when some walker landed on _z_<sup>_∗_</sup> , at which point the GFDM prediction at _z_<sup>_∗_</sup> was computed and the terminal reward issued. This requires a walker to hit essentially one cell out of the whole domain, which under sparse reward is a very low-probability event, and it wastes the fact that the reconstruction needs a _neighbourhood_ rather than a coincident point. Also, this caused many problems when it came to the reward because we had to have two structures, one for the termination and one for reaching, with the constraint that the termination was always to be less than the reaching, which caused problems when it came to the hyperparameter tuning. 

**Version 2 the bubble (current).** A box (equivalently a neighbourhood, referred to throughout as the _bubble_ ) of half-width _R_ grid cells is placed around _z_<sup>_∗_</sup> : 



and the episode terminates when the bubble contains at least _n_ evaluated points, 



with _n_ = 5 the stencil size of chapter 3. No walker need land on _z_<sup>_∗_</sup> ; the points in the bubble are used as the neighbour set for the final solve. If the episode instead reaches a step budget _K_ max it terminates by timeout. 

_5.3. The Markov Decision Process_ 

35 

Walkers are permitted to rise above the target, up to _t_<sup>_∗_</sup> + _R_ ∆ _t_ , so that the bubble can be populated from both sides in time. The final solve at _z_<sup>_∗_</sup> is correspondingly: it may use neighbours with _t > t_<sup>_∗_</sup> , whereas every intermediate solve during the rollout is restricted to causal neighbours. This asymmetry is deliberate at the present stage, the intent is to encourage walkers to build structure around the target rather than stopping beneath it, and has been tested and found to work. The 5 neighbours are then used as the stencil to find the solution at _z_<sup>_∗_</sup> , however, if if we don’t get five points inside the bubble and we reach a _Kmax_ number of moved walkers, we terminate, and use the K nearest neighbours, even if outside the box as a stencil for _z_<sup>_∗_</sup> . This should produce a low accuracy solution which will eventually push the particles to move toward the bubble and produce a good solution. 

#### **5.3.5 Reward** 

The reward has been revised more than any other component. The sequence is given in full because each revision was driven by a specific observed failure. 

**Version 1: raw error and step count.** The first terminal reward was 



with _K_ the number of steps taken, and _r_ = _−_ 1 on timeout. The constant _λ_ was chosen to place the two terms on comparable scales. 

**Failure 1: the accuracy term carried no signal.** On the toy problem the prediction errors were of order 10<sup>_−_6</sup> , while _λK_ max was of order 1. The accuracy term was therefore six orders of magnitude below the efficiency term and contributed nothing to the gradient: the agent was, in effect, optimising step count alone. A constant _β_ = 10<sup>3</sup> was introduced on the accuracy term to rescale it. 

**Failure 2: the timeout reward was horizon-blind.** The timeout reward _r_ = _−_ 1 contained no dependence on _K_ , so all timeouts scored equally regardless of how much work had been done. It was replaced by _r_ = _−_ 1 _− λK_ max so that the timeout branch was at least commensurate with the reached branch. 

**Failure 3: the ordering of the two branches was not preserved across horizons.** The design requirement is that reaching the target should always be preferable to timing out, 



At small horizons, _t_<sup>_∗_</sup> _≈_ 5∆ _t_ , this held automatically: error had not yet propagated through many prediction levels, so _−β_ Acc on reaching was always below _−_ 1. At larger _t_<sup>_∗_</sup> it failed, because accumulated error made the reached branch worse than the timeout branch. The only way to restore the ordering by tuning _β_ was to shrink it, which amounts to declaring that poor accuracy is acceptable, the opposite of the objective. The conclusion drawn was that the reward could not be fixed by choosing constants and had to be normalised so that both branches lie in a common bounded range for every horizon. 

_Chapter 5. Reinforcement Learning Formulation_ 

36 

**Version 2: normalised reward.** Both terms were mapped into [0 _,_ 1]. The efficiency term became _K/K_ max _≤_ 1 by construction, and the accuracy term was replaced by a saturating function of the error relative to a tolerance, initially min( _e/e_ tol _,_ 1), giving a uniform terminal reward _R_ = _−w_ acc bounded below by _−_ 1 in every case. 

**Version 3 logarithmic accuracy (current).** The linear saturation min( _e/e_ tol _,_ 1) resolves in one decade: errors of 10<sup>_−_2</sup> and 10<sup>_−_1</sup> are both fully saturated and indistinguishable. It was replaced by a logarithmic normalisation spanning three decades, 



so that _e ≤ e_ tol scores 0, _e ≥_ 10<sup>3</sup> _e_ tol scores 1, and the interval between is graded. With 



the terminal reward is 



with _w_ err = 1, _w_ time = 0 _._ 1 and _e_ tol = 10<sup>_−_3</sup> in the current runs. If the final solve fails to return a value, _e_ norm is set to its worst value 1. 

**A single reward structure for both branches.** Both reaching and timing out are scored by the same expression (5.17); there is no separate timeout formula. The only difference is the neighbour set used for the final solve: on reaching, neighbours are restricted to the bubble; on timeout, they are drawn from the whole visited list. The reasoning is that a timeout should not be given a structurally different reward it should simply score worse on the same scale, and the agent should learn from that that it ought to build the bubble. 

#### **5.3.6 Reward Shaping** 

The reward (5.17) is sparse: zero at every step until termination. To provide intermediate signal without altering the objective, a potential-based shaping term is added. For any function _ϕ_ of the state, adding 



leaves the optimal policy unchanged [9]. With _γ_ = 1 this is the exact difference _ϕ_ ( _s_<sup>_′_</sup> ) _−ϕ_ ( _s_ ), and with _ϕ_ = 0 at terminal states the episode total telescopes to 



a constant depending only on the initial state. Shaping is therefore free in the sense that it cannot change what the optimal policy is; the only design question is what “progress” should mean. 

Let 



_5.4. Policy Architecture_ 

37 

be the normalised distance of walker _i_ to the target, and _d_ 0 its reference value at reset. The potential is 



**What was tried.** An earlier version used min _i di_ in place of the mean. This is a poor choice for a reason worth recording: under the minimum, a move by _any_ walker other than the current closest leaves _ϕ_ unchanged, so _N −_ 1 of the _N_ walker selections receive no shaping signal at all. It also rewards a single walker sprinting ahead of the others, which by theorem 2.8 is the geometry that produces the largest _∥_ **w** _∥_ 1. The mean distributes the signal across all walker choices. A further variant, averaging only the _n_ smallest distances, interpolating between the two, with _m_ = 1 the minimum and _m_ = _N_ the mean targets exactly the points the final solve consumes and remains available if the mean proves too diffuse. 

**Scale.** With _c_ shape = 10<sup>_−_3</sup> the entire episode’s shaping contribution is 10<sup>_−_3</sup> , against a terminal reward of order 1. The per-step increment is of order 2 _×_ 10<sup>_−_5</sup> , while the valuefunction RMSE implied by the observed `value_loss` _≈_ 10<sup>_−_4</sup> is of order 10<sup>_−_2</sup> roughly 500 times larger. At this coefficient, the shaping term is below the noise floor of the value estimate and cannot be expected to influence learning; raising _c_ shape by two orders of magnitude is required before the choice of _ϕ_ becomes observable. 

### **5.4 Policy Architecture** 

The action space is a product of an _entity selection_ (which walker) and a _parameter_ (which displacement). How this product is represented turned out to matter a great deal, and four architectures were built. 

#### **5.4.1 Generation 1: Fully Shared Policy** 

The first design fed all walker positions and values, together with the target, into a single network that emitted a displacement for _every_ walker simultaneously: 



**Why it failed.** The joint action is a choice from _|A|_<sup>_N_</sup> combinations with the sixdisplacement set, 6<sup>_N_</sup> for _N_ walkers. The output is combinatorial in _N_ and cannot be represented as a single categorical distribution for any realistic walker count. 

#### **5.4.2 Generation 2 One Walker at a Time** 

The next design inverted the structure: the network takes a _single_ walker’s local tuple and emits a displacement for it, 



with the same parameters applied to each walker in turn. The output is _|A|_ regardless of _N_ , and the design showed promising results. 

_Chapter 5. Reinforcement Learning Formulation_ 

38 

**Why it failed.** There is no mechanism for choosing _which_ walker to move. The formulation collapses to a single particle being told where to go at each step, which defeats the purpose of maintaining _N_ walkers: the coordination between them. 

#### **5.4.3 Generation 3 Factored (MultiDiscrete) Heads** 

To recover walker selection, the policy was given two independent categorical heads: one over walkers and one over displacements, 



The output size is _N_ + _|A|_ rather than _N · |A|_ , and both selections are made in one step. 

**Why it failed.** A gap opened between stochastic and deterministic rollout: the policy behaved acceptably when actions were sampled and poorly when the arg-max action was taken. The cause is structural. 

Equation (5.24) is a rank-one outer product of two marginals. The joint distributions it can represent form a low-dimensional subset of the simplex over the _N · |A|_ joint actions: the factored form has ( _N −_ 1)+( _|A|−_ 1) free parameters against _N |A|−_ 1 for the full joint. What lives in the missing dimensions is exactly the _correlation between walker choice and displacement_ and this problem is maximally correlated, since “move left” has no meaning independent of which walker moves. The optimal policy has the form “if walker 3, go left; if walker 7, go right”, which (5.24) cannot express: putting mass on walkers _{_ 3 _,_ 7 _}_ and moves _{_ left _,_ right _}_ necessarily also puts mass on the pairs (3 _,_ right) and (7 _,_ left). 

Under deterministic rollout the action taken is �arg max _i π_<sup>walker</sup> _,_ arg max _j π_<sup>move�</sup> , a pair assembled from two marginals; when both marginals are near-uniform, as they are in the symmetric case above, this is essentially arbitrary and lands on a pair the policy never intended. The deterministic stochastic gap is thus a symptom of representing a correlated policy with a rank-one approximation, not a defect of the arg-max operation. 

Factored heads are appropriate when the sub-actions are genuinely independent, for example independent joint torques on a robot. They are inappropriate for entity-selection _×_ parameter spaces, which is the structure here. 

#### **5.4.4 Generation 3b Flattened Joint Action (current)** 

The fix was to stack every (walker _, δx, δt_ ) combination into one list and select a single index from it: 



so that the policy is a single softmax over the full joint action set: 



This representation is full-rank any correlation between walker and displacement is expressible, so the arg-max is the genuine joint mode and the deterministic–stochastic gap closes by construction. With _N_ = 35 and _|A|_ = 3 the output layer has 105 units. 

_5.5. Action Masking_ 

39 

#### **5.4.5 Generation 4 Shared Encoder with Joint Softmax (proposed)** 

The flattened representation solves the correlation problem but reintroduces a different inefficiency: the network sees an ordered list of walkers and must learn the rule “should this walker move, and where” once per input slot. With _N_ = 35 that is 35 redundant copies of the same function, and nothing informs the network that the walkers are interchangeable. 

Generation 2 had exactly the missing property. The natural synthesis built but not yet trained applies a shared encoder per walker and then a single joint softmax: 





with _fθ_ and _gφ_ shared across all walkers, followed by a softmax over the flattened _N ×|A|_ grid. This is full-rank like generation 3b, permutation-equivariant like generation 2, and has a parameter count independent of _N_ which matters directly for the “start small, scale up” methodology of section 5.3.3. 

### **5.5 Action Masking** 

Action masking was not part of the original formulation and was added in response to a specific failure. 

**The failure: livelock on rejected actions.** By theorem 5.1, a rejected move leaves the observation exactly as it was. A policy is a function of the observation. Therefore, having selected an action that is rejected, the policy is presented with the identical observation and selects the identical action indefinitely. In practice a two-action cycle was also observed: action _A_ rejected, action _B_ rejected, _A_ again, and so on, with the agent making no progress while consuming its step budget. Stochastic sampling escapes such cycles eventually, but only by wasting a large fraction of the episode. 

**The remedy.** The environment exposes a boolean mask over the _N |A|_ joint actions, and training uses maskable PPO, which renormalises the policy over admissible actions only. An action is masked out when: 

1. the destination lies outside the domain, or above the ceiling _t_<sup>_∗_</sup> + _R_ ∆ _t_ ; 

2. the destination cell is already occupied in _V_<sup>(</sup><sup>_k_)</sup> (collision); 

3. the destination cell recently failed a GFDM solve. 

The first two are exactly computable before acting. The third cannot be, since whether a solve succeeds is only discovered by attempting it; a cell that has failed is therefore blocked and released once the visited list has grown by a further _k_ points, on the reasoning that the stencil available at that cell will have changed by then. If every action is masked, the mask is cleared rather than leaving the agent with no legal move. 

_Chapter 5. Reinforcement Learning Formulation_ 

40 

Masking removed the livelock and produced the first sustained training progress. It is, in retrospect, the single most consequential implementation change in the RL component, and it is a direct consequence of the state being invariant under rejection a property of the MDP design, not of the learning algorithm. 

### **5.6 Admissibility Constraints under RL** 

The reconstruction environment of chapter 3 enforces four families of admissibility condition: two-sided spatial coverage, a bound on cond( **A** ), a bound on the largest weight magnitude (max _i |wi| ≤ γw/n_ with _γw_ = 3), and a lower bound on negative weights (min _i wi ≥−_ 1). Under random candidate selection these guarantee stencil quality, and table 4.2 shows they reject the majority of attempts. 

Carried unchanged into the RL environment, they caused a distinct problem. With all four active the walkers can barely move: nearly every proposed step is rejected, so _K_ max must be raised substantially for a walker to reach the target at all, and the reach rate collapses with high compute needed. Under a sparse terminal reward this is fatal in a specific way, i.e. if the agent rarely reaches the target, it never discovers that a large reward exists there, and no amount of additional training helps. The constraints were therefore relaxed, on the principle that the policy should learn the dynamics rather than be blocked by the admissibility conditions. In the current environment the two weight constraints are disabled; the conditioning tests remain. 

**Remark 5.3** (What the relaxation costs) **.** By section 2.3 the error bound has exactly two controllable factors, _∥_ **w** _∥_ 1 and _h_ ; and by theorem 2.7 _∥_ **w** _∥_ 1 is simultaneously the per-level error amplification factor. The two disabled constraints are precisely the bounds on _∥_ **w** _∥_ 1: for _n_ = 5, max _i |wi| ≤_ 0 _._ 6 caps _∥_ **w** _∥_ 1 at about 3, and min _i wi ≥−_ 1 is a weak form of the positivity condition (2.22). Relaxing them therefore removes the only control the environment had over both the bound and the accumulation rate. 

### **5.7 Training Setup** 

Training uses maskable PPO on a vectorised environment. Representative settings for the Diffusion and the Burger’s configuration are: 

_5.7. Training Setup_ 

41 

|Parameter|Value|
|---|---|
|Algorithm|Maskable PPO, MLP policy<br>|
|Parallel environments|12 (subprocess)<br>|
|Learning rate|2_×_10<sup>_−_4</sup>|
|Clip range|0_._1|
|Rollout length|1024|
|Batch size|1024|
|Discount _γ_<br>fi|1_._0|
|Entropy coefficient|0_._01|
|Device|CPU|
|Walkers _N_|_N_|
|Displacements|_A_|
|Neighbours _n_|5|
|Bubble radius _R_|3 to 4|
|Step budget _K_max|10_× t_<sup>_∗_</sup>|
|_w_err_, w_time|1_._0_,_ 0_._1<br>|
|_e_tol|10<sup>_−_3</sup><br>|
|_c_shape|10<sup>_−_3</sup>|



**Device.** GPU execution was tested and found _slower_ than CPU. This is expected: the policy network is small, and the cost is dominated by the environment step neighbour search, and a 3 _×_ 5 least-squares solve which runs on CPU across subprocesses. Transfer overhead outweighs any gain. 

**Target scheduling.** The environment accepts a schedule of targets _{t_<sup>_∗_</sup> _}_ and _{x_<sup>_∗_</sup> _}_ with a per-target step budget. At the start of each episode a target is drawn from the schedule. The idea came directly from the change to relative coordinates in section 5.3.2: since altering _t_<sup>_∗_</sup> and _x_<sup>_∗_</sup> alters the state of every walker, each target is effectively a distinct set of training examples, and scheduling adds examples without discarding earlier ones. 

Two clarifications should be recorded. First, the implemented scheduler samples targets _jointly_ uniformly at random each episode rather than running a _sequential_ curriculum in which the policy is trained to convergence on a short horizon and then warm-started on a longer one. The transfer argument that motivated scheduling is really an argument for the sequential form, and that has not been tested. Second, the runs reported below use a single target, so _t_<sup>_∗_</sup> norm<sup>and</sup><sup>_x∗_</sup> norm<sup>areconstantinputsandthegeneralisationmachineryis</sup> inactive. 

**Generalisation.** Scheduling over small _t_<sup>_∗_</sup> and small _x_<sup>_∗_</sup> was tested and gave reasonable results within the trained range, but did not extrapolate across the full range. This is recorded as a partial result: the policy generalises where it has seen examples and does not beyond. 

_Chapter 5. Reinforcement Learning Formulation_ 

42 

### **5.8 Results** 

#### **5.8.1 Short horizons: convergence** 

At _t_<sup>_∗_</sup> = 10 ∆ _t_ the formulation converges. A representative deterministic rollout of the trained policy reaches the target in _K_ = 11 steps with terminal error 3 _._ 27 _×_ 10<sup>_−_5</sup> , against a tolerance _e_ tol = 10<sup>_−_3</sup> . The visited cloud is a narrow tent converging on _z_<sup>_∗_</sup> from both sides, with the large majority of walkers never leaving the initial condition. Horizons as short as 2–3 time steps converge readily. 

**Remark 5.4.** At this horizon the achieved error is well below _e_ tol, so _e_ norm = 0 identically and the accuracy term contributes nothing. The reward reduces to the efficiency term and the shaping, and the agent is in effect a pure step-count minimiser. Consequently the tent shape in the rollout should not be read as evidence for framing (b): the shortest way to populate a neighbourhood of _z_<sup>_∗_</sup> is to send the nearest walkers directly at it, which produces the same picture. Distinguishing physics from shortest path requires the envelope measurement of section 5.10. 

#### **5.8.2 Long horizons: no convergence** 

At _t_<sup>_∗_</sup> = 50 ∆ _t_ and beyond the policy does not converge. The following are steady-state values from a run at 3 _._ 3 _×_ 10<sup>7</sup> timesteps, stable across the logging window: 

|Quantity|Value|
|---|---|
|Reached rate|0_._53–0_._59, no trend|
|Mean error (successful solves)|3_._9–4_._6_×_10<sup>_−_2</sup><br>|
|Mean error on reaching|1_._16–1_._17_×_10<sup>_−_2</sup>|
|Mean _r_acc|_−_0_._88 to _−_0_._91|
|Mean _r_eff|_−_0_._063|
|Episode length|3_._1–3_._4_×_10<sup>3</sup>|
|Entropy|3_._69–3_._99 nats|
|Explained variance|0_._56–0_._97|
|Value loss|1_._8_×_10<sup>_−_5</sup>–2_._6_×_10<sup>_−_4</sup>|



Three observations follow directly. 

**The policy is not improving.** The mean error on reaching is constant to three significant figures across tens of millions of timesteps. Whatever determines that error, it is not the policy. 

**The policy has not committed.** An entropy of 3 _._ 9 nats corresponds to exp(3 _._ 9) _≈_ 49 effective actions. After 3 _._ 3 _×_ 10<sup>7</sup> steps the policy is still spreading its mass over roughly half the action set, which is what one expects when committing yields no advantage. 

**Credit assignment is not the bottleneck.** Explained variance is high and value loss is small. This does not indicate that the value function has solved a hard problem it indicates that returns barely vary, since _G_<sup>¯</sup> = _−_ 0 _._ 95 _±_ 0 _._ 01 throughout. There is little to assign credit for. 

_5.9. Diagnosis_ 

43 

### **5.9 Diagnosis** 

#### **5.9.1 Most episodes receive a constant reward** 

The mean accuracy penalty is ¯ _e_ norm = 0 _._ 907. But the mean error over episodes whose final solve _succeeded_ is 4 _._ 0 _×_ 10<sup>_−_2</sup> , which by (5.15) corresponds to _e_ norm = log10(40) _/_ 3 = 0 _._ 53. These reconcile only if a large fraction _f_ of episodes score the ceiling value 1: 



Since the error is recorded only when the solve returns a value, those episodes are ones in which the final solve at _z_<sup>_∗_</sup> _failed outright_ . 

This is **??** realised: roughly four episodes in five satisfy the termination condition or exhaust the budget, attempt the final solve, and receive the maximum accuracy penalty because the points available do not form an admissible stencil. For those episodes the reward is a constant independent of everything the agent did. A policy cannot be improved by a signal that does not vary, which explains the frozen error, the undecided entropy, and the flat return simultaneously. 

#### **5.9.2 Error growth is geometric, not linear** 

The second observation concerns why the achieved error is what it is. Comparing horizons: at _t_<sup>_∗_</sup> = 10∆ _t_ the error is 3 _._ 27 _×_ 10<sup>_−_5</sup> and at _t_<sup>_∗_</sup> = 50∆ _t_ it is 1 _._ 16 _×_ 10<sup>_−_2</sup> , a ratio of 355. By theorem 2.7, a stencil family with _∥_ **w** _∥_ 1 = 1 accumulates error _linearly_ in the number of prediction levels, which would predict a ratio of 50 _/_ 10 = 5. The observed ratio implies an average amplification factor 



per level geometric growth. The consequences match the observations: at ten levels 1 _._ 158<sup>10</sup> _≈_ 4, harmless; at fifty levels 1 _._ 158<sup>50</sup> _≈_ 1 _._ 5 _×_ 10<sup>3</sup> , fatal. 

#### **5.9.3 Where the amplification comes from** 

The value 1 _._ 158 lies between the two stencil regimes the current action space can produce. Evaluating _∥_ **w** _∥_ 1 for realisable geometries: 

|Geometry|_∥_**w**_∥_1|min_i wi_|cond(**A**)|positive?|
|---|---|---|---|---|
|Front, 3 wide _×_2 deep|1_._000|+0_._008|4_._64|yes|
|Front, 5 wide _×_1 deep|1_._000|+0_._034|4_._88|yes|
|Single-walker zigzag|2_._133|_−_0_._300|5_._66|no|



A coordinated _front_ of walkers advancing together produces a convex combination: all weights positive, _∥_ **w** _∥_ 1 = 1 exactly, and by theorem 2.6 no amplification. A _single walker_ climbing alone cannot do this. A strictly vertical trail makes the second and third rows of **A** both proportional to ∆ _ti_ , hence linearly dependent, and the solve is rejected on conditioning; the walker must therefore zigzag laterally to break the degeneracy. Zigzagging restores conditioning and indeed the trained policy discovers this behaviour but produces negative weights and _∥_ **w** _∥_ 1 _≈_ 2 _._ 13. An observed average of 1 _._ 158 is consistent with a mixture of the two. 

_Chapter 5. Reinforcement Learning Formulation_ 

44 

Two points deserve emphasis. First, this is a _stability_ property, not a conditioning one: the zigzag has cond( **A** ) = 5 _._ 66 against the front’s 4 _._ 64, so the surviving admissibility test passes it comfortably (theorem 2.8). Second, the zigzag is a genuine and interpretable discovery by the policy it is the minimal lateral perturbation that keeps the Taylor system solvable but it is a discovery about GFDM conditioning, not about the PDE. 

#### **5.9.4 Summary of the diagnosis** 

Two independent mechanisms are at work, and they compound: 

1. the reward is constant for roughly 80% of episodes, because termination does not imply an admissible stencil ( **??** ); 

2. the achievable error grows geometrically with horizon, because the weight-norm constraints that guarantee _∥_ **w** _∥_ 1 _≈_ 1 were relaxed (theorem 5.3). 

The first removes the learning signal; the second sets a ceiling on what could be learned even if the signal were present. Both are properties of the MDP design rather than of PPO, and neither is addressed by further training. 

### **5.10 Open Problems and Next Steps** 

**Make termination and success the same predicate.** The single highest- value change. Terminating when an admissible stencil exists at _z_<sup>_∗_</sup> rather than when _n_ points happen to lie nearby would ensure that reaching always produces a graded reward, eliminating the constant-reward regime identified in section 5.9. 

**Return** _∥_ **w** _∥_ 1 **to the objective.** Rather than reinstating the weight constraints as hard rejections, which caused the exploration failure of section 5.6, _∥_ **w** _∥_ 1 can enter the reward as a soft penalty. This has three attractions: it directly targets the amplification factor of theorem 2.7; it is available at _every_ accepted move rather than only at termination, converting a sparse signal into a dense one; and it requires no knowledge of the exact solution. 

**Train without the analytical solution.** The reward currently calls _u_ true( _z_<sup>_∗_</sup> ), so the method can only be trained where the answer is already known a hard limit on framing (a). The bound (2.20), _∥_ **w** _∥_ 1 _C h_<sup>2</sup> , is computable from the stencil alone given an estimate of _C_ , and section 4.2 shows it tracks the true error closely. Substituting the bound for the exact error would make the method self-contained. 

**Measure the envelope.** To decide framing (b), fit the half-width _w_ of the visited cloud against lookback _τ_ = _t_<sup>_∗_</sup> _− t_ as a power law _w ∝ τ_<sup>_p_</sup> . Then _p ≈_ 2<sup><u>1</u>indicatesthe</sup> diffusive scale, _p ≈_ 1 with slope matching the advection speed indicates characteristic following, and _p ≈_ 1 at the maximum action speed indicates that the observed structure is a shortest-path artifact. This is a single figure and requires no new machinery. 

**Work–precision comparison.** Plot terminal error against the number of evaluated points for the learned policy, a uniform grid, and the masked-random policy. This is the 

_5.11. Experimental Record of the Design Iterations_ 

45 

conventional presentation in the numerical solver literature and converts the efficiency claim into a form directly comparable with classical methods. 

**Sequential curriculum.** Train to convergence at a short horizon and warm-start a longer one, rather than sampling horizons jointly. The relative- coordinate state was chosen partly to make this possible and the sequential form has not been tested. 

**Randomised initial conditions.** Required to separate learning from memorisation ( **??** ), and the point at which _ui_ must return to the state. 

### **5.11 Experimental Record of the Design Iterations** 

The preceding sections describe what was tried and why each version was replaced. This section attaches the measurements. Every number below comes from a saved training run or from the stored output of the notebook that produced it. 

#### **5.11.1 How runs are identified** 

Training runs are stored in directories whose names encode the configuration. Three naming conventions were used, corresponding to three eras of the reward function: 

|Era|Directory pattern|Reward|
|---|---|---|
|1|`t{t*}_lam{`_λ_`}_beta{`_β_`}_K{K`max`}_N{N}`|raw error, _−|e| −λK_|
|2|`t{t*}_errtol{e}_werr{w}_wtime{w}_N{N}_c{c}`|normalised, (5.17)|
|3|as era 2, with `_R{R}` appended|normalised, with the bubble|



The names record the numerical constants but not the structural choices, i.e. which policy architecture, which action set, and which state definition were in use. Those were recovered from the saved model checkpoints, which store the observation space, the action space and the policy class. 

In total the record contains 139 distinct configurations, 667 checkpoints and approximately 9,000 saved figures so far (as of 17-8-2026). 

#### **5.11.2 Policy architecture** 

**Generation 1, fully shared.** This version did not learn. Over 1 _._ 6 _×_ 10<sup>5</sup> timesteps the reached rate _fell_ from 0 _._ 70 to 0 _._ 55 and the mean episode reward fell from _−_ 0 _._ 30 to _−_ 0 _._ 45, while the episode length grew from 194 to 263 steps. The explained variance of the value function also collapsed, from 0 _._ 24 to 0 _._ 08. The run was stopped early because every indicator was moving in the wrong direction. 

**Generation 2, one walker at a time.** This version worked. Over 10<sup>6</sup> timesteps the reached rate rose from 0 _._ 04 to 0 _._ 98, the mean reward from _−_ 95 _._ 8 to _−_ 2 _._ 87, and the episode length fell from 385 to 40 _._ 4 steps. The error at the target improved from 1 _._ 14 _×_ 10<sup>_−_3</sup> to 5 _._ 63 _×_ 10<sup>_−_4</sup> . It was abandoned not because it performed badly but because it has no mechanism for choosing which walker to move, as explained in section 5.4. 

_Chapter 5. Reinforcement Learning Formulation_ 

46 

**Generation 3b, flattened joint action.** Over 1 _._ 4 _×_ 10<sup>7</sup> timesteps the reached rate rose from 0 _._ 71 to 0 _._ 80. The error at the target did not improve; it drifted from 1 _._ 52 _×_ 10<sup>_−_5</sup> to 4 _._ 30 _×_ 10<sup>_−_5</sup> . This is the version still in use. 



<!-- Start of picture text -->
Walker trajectories in x-t domain<br>0.10<br>0.08<br>0.06<br>-«*<br>\<br>aos ><br>0.02 ‘<br>*<br>0.0000 02 o4 06 08 10<br><!-- End of picture text -->

Figure 5.1: Generation 1, fully shared policy. The walkers climb in _t_ but ignore the target entirely: no trajectory turns toward _z_<sup>_∗_</sup> (red star). Over 1 _._ 6 _×_ 10<sup>5</sup> timesteps the reached rate fell from 0 _._ 70 to 0 _._ 55 and the mean reward from _−_ 0 _._ 30 to _−_ 0 _._ 45, so the run was stopped early. Here _N_ = 10 walkers, clip range 0 _._ 2, learning rate 3 _×_ 10<sup>_−_4</sup> . 

#### **5.11.3 State space** 

The state definition passed through five versions, each identifiable from the observation length recorded in the checkpoints: 

|Stage|Observation|Contents|Run directories|
|---|---|---|---|
|1|3_N_ + 2|absolute coordinates, with _ui_, with target|`runs1`–`runs8`|
|2|3_N_|with _ui_, _target removed_|`runs9`, `runs10`, `runs13`|
|3|2_N_|_ui_ removed as well|`runs14`|
|4|2_N_ + 1|relative, _t_<sup>_∗_</sup>restored, no _x_<sup>_∗_</sup>|`runs14`–`runs17`|
|5|2_N_ + 2|relative, _t_<sup>_∗_</sup>and _x_<sup>_∗_</sup>(current)|`runs21` onward|



Stage 2 is the experiment referred to in section 5.3.2 as omitting the target from the state. Stage 4 is the intermediate version in which _t_<sup>_∗_</sup> was restored but _x_<sup>_∗_</sup> had not yet been added. 

#### **5.11.4 Reward, era 1: the** _λ_ **-** _β_ **form** 

The two failures described in section 5.3.5 are visible directly in the training curves. 

**un-normalized reward structure** The problem with this is that _λ_ and _β_ need to be adjusted for each run. Which is not sustainable and would cause an issue if not scaled properly between each run the other because different ratios of them will cause different 

_5.11. Experimental Record of the Design Iterations_ 

47 



<!-- Start of picture text -->
ons 2 ne<br>0150. 2 tenes<br>0.000<br><!-- End of picture text -->



<!-- Start of picture text -->
(a) t ∗ = 4 ∆ t .<br><!-- End of picture text -->



<!-- Start of picture text -->
03s 2 ne<br>030 2 tenes<br>0.00 —<br><!-- End of picture text -->



<!-- Start of picture text -->
(b) t ∗ = 8 ∆ t . N = 8 walkers.<br><!-- End of picture text -->

Figure 5.2: Generation 2, one walker at a time, at two horizons. The target is reached in both cases, and over 10<sup>6</sup> timesteps the reached rate rose from 0 _._ 04 to 0 _._ 98 with the error at _z_<sup>_∗_</sup> improving from 1 _._ 14 _×_ 10<sup>_−_3</sup> to 5 _._ 63 _×_ 10<sup>_−_4</sup> . The trajectories are, however, because the same policy is applied independently to each walker’s local tuple, every walker responds the walkers cannot coordinate, and the movements is mostly were dictated by the constraints from the GFDM solver which later (in later generations) were removed. 





(a) Stage 1, 3 _N_ + 2: absolute, (b) Stage 2, 3 _N_ : target rewith _ui_ , with target. moved. 



(d) Stage 4, 2 _N_ + 1: _t_<sup>_∗_</sup> restored. 



<!-- Start of picture text -->
a<br><!-- End of picture text -->

(c) Stage 3, 2 _N_ : _ui_ removed as well. 



<!-- Start of picture text -->
1 +<br><!-- End of picture text -->

(e) Stage 5, 2 _N_ + 2: _x_<sup>_∗_</sup> added (current). 

Figure 5.3: The five state definitions, one representative rollout each. Both stages use _t_<sup>_∗_</sup> = 10 ∆ _t_ , _N_ = 45, _λ_ = 0 _._ 01 and _β_ = 10<sup>4</sup> . Stages 3 and 4 likewise share _N_ = 26 and _β_ = 10<sup>4</sup> . Stage 5 belongs to the normalised-reward era, so its rewards are not comparable with the others, but the trajectory geometry is. More than one factor was changed in the process, so it is not a direct comparison between policy architectures. The reason for these changes is scalability and generalization. Most of them failed in both. 

_Chapter 5. Reinforcement Learning Formulation_ 

48 

reward structures and thus different policy architectures. This iteration included both the no-beta version and the beta version, but constant and not normalized. 



Figure 5.4: _λ_ = 0 _._ 005, _β_ = 100. The reached rate falls to zero; every episode times out. The failure mode of the unnormalised reward. Neither 

**The** _β_ **sweep.** Because the failures pull in opposite directions, _β_ was searched over five orders of magnitude, from 10<sup>2</sup> to 10<sup>7</sup> . The results were logical but this method was not sustainable for all the _t_<sup>_∗_</sup> _s_ because at later stages each run needs millions of episodes, and for larger betas, more training episodes are needed (for the agent to know which route will lead to better accuracy). 







(a) Small _β_ = 10<sup>3</sup> (b) Moderate _β_ = 10<sup>4</sup> (c) Large _β_ = 10<sup>6</sup> 

Figure 5.5: Effect of the accuracy weight _β_ at fixed _λ_ = 0 _._ 01. Small _β_ leaves the accuracy term inactive. All the training was done on the same number of episodes here for clear comparison, but as can be seen for _β_ = 10<sup>6</sup> , the policy didn’t converge to an optimised one. 

#### **5.11.5 Reward, era 2: normalisation** 

Normalising both terms into [0 _,_ 1] removed the ordering problem, because both branches are then bounded below by _−_ 1 regardless of the horizon. 

#### **5.11.6 Termination: the bubble** 

#### **5.11.7 Additional ablations present in the record** 

Further experiments exist in the archive and worth mentioning, including a single walker moving in the x-t domain, which showed an interesting generalization even when trained only on one _t_<sup>_∗_</sup> , but still showed bad low accuracy when generalized. 

_5.11. Experimental Record of the Design Iterations_ 

49 



<!-- Start of picture text -->
tstares0. | x stara031 | timeout | step 4.700376<br><!-- End of picture text -->

Figure 5.6: A representative run under the normalised reward at _t_<sup>_∗_</sup> = 50 ∆ _t_ . It worked for small (toy) _t_<sup>_∗_</sup> but as can be seen, it still failed to scale to larger _t_<sup>_∗_</sup> 



<!-- Start of picture text -->
vretOdt | x#H051 | reached | revarde-0.011<br>Full domain Bunbie<br>zoom — reached | era3.42605 | ka22<br>oo oon<br>coi tii oon prvemreeeceeeeeeecenerigcne nny<br>Teh 0.010 H f ™<br>~ \ ~ 0.009 i RO ? NN<br>006 \ H i H \<br>0.004 }t \\ 0.008 Hnesj H<br>‘\<br>0.002 } \ 07<br>i‘<br>\ 0.006<br><!-- End of picture text -->

Figure 5.7: After convergence. 

Figure 5.8: Walker trajectories under the bubble termination criterion at _t_<sup>_∗_</sup> = 10 ∆ _t_ , _N_ = 50, _R_ = 2. The dashed box is the bubble _BR_ ( _z_<sup>_∗_</sup> ) and the star is the target. 

_Chapter 5. Reinforcement Learning Formulation_ 

50 

Also, a curriculum was used in each stage to study whether it would actually help speed up the training and generalization across more _t_<sup>_∗_</sup> _s_ , which are yet to be included in this document,. 

# **Chapter 6** 

# **Conclusions and Next Steps** 

### **6.1 Summary of Completed Work** 

The following components are complete and validated: 

1. **Taylor-constrained local predictor.** Derived from first principles; error bound proved and verified numerically. 

2. **Recovery of classical FD stencils.** The 2nd-order (FTCS) and 4th-order FD schemes are exactly recovered as special cases of the framework, providing a strong consistency check. 

3. **Full space–time rollout.** The algorithm produces 25,000 solution points for the advection–diffusion equation with mean error 2 _._ 34 _×_ 10<sup>_−_3</sup> against a fine FD reference. 

4. **Failure mode characterisation.** A convergence study at three resolutions identifies the dominant failure modes (neighbour scarcity, ill-conditioning, weight norm growth) and their dependence on point density. 

### **6.2 Immediate Next Steps** 

1. **Speed up neighbour search.** Replace the expanding-box search with a _k_ -d tree or ball-tree spatial index to reduce wall time by at least an order of magnitude. 

2. **RL environment interface.** s 

3. **UQ formalisation.** Extend the preliminary UQ study to quantify uncertainty in the solution cloud and use it as an exploration signal for the RL agent. 

4. **RL agent design and training.** Begin with a simple policy (greedy on local error estimate) as a baseline, then move to a learned policy (e.g. DQN or PPO on the discretised action space). 

51 

# **Bibliography** 

- [1] J. J. Benito, F. Ureña, and L. Gavete. Influence of several factors in the generalised finite difference method. _Applied Mathematical Modelling_ , 25(12):1039–1053, 2001. 

- [2] J.J. Benito, F. Ureña, and L. Gavete. Influence of several factors in the generalized finite difference method. _Applied Mathematical Modelling_ , 25(12):1039–1053, 2001. 

- [3] B. Fornberg and N. Flyer. _A Primer on Radial Basis Functions with Applications to the Geosciences_ . SIAM, Philadelphia, 2015. 

- [4] Corbin Foucart, Aaron Charous, and Pierre F.J. Lermusiaux. Deep reinforcement learning for adaptive mesh refinement. _Journal of Computational Physics_ , 491:112381, 2023. 

- [5] A. M. Gambaruto. Local polynomial regression and filtering for a versatile mesh-free PDE solver. _International Journal for Numerical Methods in Fluids_ , 2026. Early view, `https://doi.org/10.1002/fld.70069` . 

- [6] L. Gavete, M. L. Gavete, and J. J. Benito. Improvements of generalised finite difference method and comparison with other meshless method. _Applied Mathematical Modelling_ , 27(10):831–847, 2003. 

- [7] Michael Griebel, Marc Alexander Schweitzer, et al. _Meshfree methods for partial differential equations II_ . Springer, 2005. 

- [8] Peter Lancaster and Kes Salkauskas. Surfaces generated by moving least squares methods. _Mathematics of computation_ , 37(155):141–158, 1981. 

- [9] Andrew Y Ng, Daishi Harada, and Stuart Russell. Policy invariance under reward transformations: Theory and application to reward shaping. In _Icml_ , volume 99, pages 278–287. Citeseer, 1999. 

- [10] Tomasz Plewa, Timur Linde, V Gregory Weirs, et al. Adaptive mesh refinementtheory and applications. _Lecture notes in computational science and engineering_ , 41:3–5, 2005. 

- [11] Jiachen Yang et al. Reinforcement learning for adaptive mesh refinement. _arXiv preprint arXiv:2103.12345_ , 2021. 

- [12] Zhiyin Zheng and Xiaolin Li. Theoretical analysis of the generalized finite difference method. _Computers & Mathematics with Applications_ , 120:1–14, 2022. 

52 

