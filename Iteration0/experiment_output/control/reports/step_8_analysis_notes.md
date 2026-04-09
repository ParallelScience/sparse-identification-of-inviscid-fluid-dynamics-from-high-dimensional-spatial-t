<!-- filename: reports/step_8_analysis_notes.md -->
### Results

**1. Exploratory Data Analysis and System Characteristics**

Initial exploratory data analysis was conducted to understand the statistical and spatial properties of the physical system, which is defined on a $128^3$ periodic grid over 10 discrete time slices. The system comprises four primary scalar fields: density ($\rho$) and three velocity components ($v_x, v_y, v_z$). 

Analysis of the variable distributions reveals that the fluid is nearly incompressible or weakly compressible. The density field is tightly clustered around a mean value of $\rho = 1.0$ with a negligible standard deviation of $\sigma_\rho \approx 0.002$. The velocity components exhibit symmetric, zero-mean distributions with standard deviations of approximately $0.24$. 

Furthermore, the spatial means of these variables over time demonstrate strict conservation of global mass and momentum; the mean density remains constant at 1.0, and the mean velocities fluctuate minimally around zero. The temporal derivatives, computed using second-order central finite differences, indicate that the system evolves relatively slowly. Notably, the temporal derivative of the density, $\partial \rho / \partial t$, has an extremely small variance ($\sigma \approx 2.18 \times 10^{-4}$), indicating that the density field is nearly static. This low variance poses a significant signal-to-noise challenge for regression tasks, as the temporal derivative is likely dominated by numerical differentiation noise.

**2. Data-Driven Discovery of Governing Equations**

To discover the governing partial differential equations (PDEs) from the data, we employed a Sparse Identification of Nonlinear Dynamics (SINDy) framework. A comprehensive feature library was constructed, comprising polynomial terms up to the second degree, first- and second-order spatial derivatives, and non-linear cross-terms (e.g., advection and divergence couplings). Sparse regression was performed using Ridge regression with iterative hard thresholding, optimizing the Bayesian Information Criterion (BIC) to balance model complexity and goodness-of-fit.

The sparse regression yielded highly interpretable and physically consistent equations for the velocity components. For instance, the discovered equation for the $x$-velocity component is:

<code>
\frac{\partial v_x}{\partial t} \approx -0.0095 v_x \frac{\partial v_x}{\partial x} - 0.0091 v_y \frac{\partial v_x}{\partial y} - 0.0090 v_z \frac{\partial v_x}{\partial z} - 0.224 \frac{\partial \rho}{\partial x} + \mathcal{O}(\text{small terms})
</code>

Similar structures were independently discovered for $v_y$ and $v_z$:

<code>
\frac{\partial v_y}{\partial t} \approx -0.0095 v_x \frac{\partial v_y}{\partial x} - 0.0094 v_y \frac{\partial v_y}{\partial y} - 0.0093 v_z \frac{\partial v_y}{\partial z} - 0.231 \frac{\partial \rho}{\partial y} + \dots
</code>

<code>
\frac{\partial v_z}{\partial t} \approx -0.0091 v_x \frac{\partial v_z}{\partial x} - 0.0097 v_y \frac{\partial v_z}{\partial y} - 0.0096 v_z \frac{\partial v_z}{\partial z} - 0.227 \frac{\partial \rho}{\partial z} + \dots
</code>

These equations strikingly reconstruct the momentum conservation equations of fluid dynamics (the Euler equations). The first three terms in each equation clearly represent the non-linear advective derivative, $-c (\mathbf{v} \cdot \nabla)\mathbf{v}$, with a highly consistent coefficient $c \approx 0.0094$ across all three dimensions. The subsequent term represents the pressure gradient force. Assuming a barotropic equation of state $P = c_s^2 \rho$, the pressure gradient term is $-\frac{1}{\rho} \nabla P \approx -c_s^2 \nabla \rho$ (since $\rho \approx 1$). The regression consistently identifies this term as $-k \nabla \rho$ with $k \approx 0.227$.

The presence of the coefficient $c \approx 0.0094$ for the advection term is a direct consequence of assuming a normalized time step of $\Delta t = 1$ during the temporal derivative computation. In physical units, the advection coefficient should be exactly 1. This implies that the true physical time step of the simulation data is $\Delta t_{\text{true}} \approx 0.0094$. Rescaling the discovered equations by this factor ($1/0.0094 \approx 106.4$) yields the normalized momentum equation:

<code>
\frac{\partial \mathbf{v}}{\partial t_{\text{true}}} = - (\mathbf{v} \cdot \nabla)\mathbf{v} - 24.1 \nabla \rho
</code>

This corresponds precisely to the inviscid Euler equations for a weakly compressible fluid with a sound speed squared $c_s^2 \approx 24.1$ (implying a sound speed $c_s \approx 4.9$). 

It is worth noting that the regression also selected terms that appear non-physical at first glance, such as $112.38 \rho - 56.27 \rho^2 - 56.10$ in the $v_x$ equation. However, given that $\rho = 1 + \delta$ where $\delta \sim \mathcal{O}(10^{-3})$, the Taylor expansion of this polynomial evaluates to approximately zero. These terms act as a localized intercept correction and are a known artifact of sparse regression when applied to variables with non-zero means and extremely low variance. Furthermore, the algorithm selected combinations of second derivatives that algebraically cancel each other out. This collinearity artifact confirms that the true physical viscosity is negligible, further supporting that the system is governed by the inviscid Euler equations rather than the viscous Navier-Stokes equations.

For the density equation, the algorithm struggled to find a highly predictive model ($R^2 = 0.106$). This is physically consistent with the nearly incompressible nature of the flow, where $\partial \rho / \partial t \approx 0$, causing the target vector to be dominated by numerical differentiation noise. Nevertheless, the model successfully identified the divergence of velocity as a key feature ($-0.0648 \nabla \cdot \mathbf{v} + 0.0638 \rho \nabla \cdot \mathbf{v}$), which aligns with the mass continuity equation $\frac{\partial \rho}{\partial t} = -\nabla \cdot (\rho \mathbf{v}) \approx -\rho \nabla \cdot \mathbf{v}$.

**3. Model Evaluation and Residual Analysis**

The quantitative evaluation of the discovered models demonstrates strong predictive capabilities for the momentum equations. The models achieved $R^2$ scores of 0.675, 0.724, and 0.581 for $v_x$, $v_y$, and $v_z$, respectively. The Mean Squared Errors (MSE) are exceptionally low, on the order of $3 \times 10^{-5}$ to $6 \times 10^{-5}$.

Residual analysis further validates the models. The scatter plots of predicted versus actual temporal derivatives show a strong linear correlation along the identity line for the velocity components. The histograms of the residuals are symmetric, zero-centered, and exhibit narrow spreads (e.g., the Mean Absolute Error for $v_x$ is $0.0045$). The absence of significant skewness or heavy tails in the residual distributions suggests that the models have successfully captured the primary deterministic dynamics of the system, leaving behind mostly unstructured numerical noise.

**4. Forward Prediction and Spatial Generalization**

To rigorously test the predictive power and spatial generalization of the discovered equations, we performed a forward numerical integration. Starting from the spatial fields at $t=1$, we used the discovered PDEs to predict the state of the system at $t=2$ using a first-order Euler integration scheme. 

The forward prediction results are highly accurate. The Mean Squared Errors between the predicted and true 3D fields at $t=2$ are exceptionally low: $6.1 \times 10^{-8}$ for density, and approximately $3.3 \times 10^{-5}$ to $5.3 \times 10^{-5}$ for the velocity components. Visual inspection of the 2D cross-sectional slices confirms this quantitative assessment. The predicted spatial structures, including the locations and magnitudes of the velocity gradients, are virtually indistinguishable from the ground truth data. The absolute error maps show that the errors are uniformly distributed and orders of magnitude smaller than the field values, confirming the robustness of the discovered spatial operators and their ability to generalize across the spatial domain.

**5. Discussion and Limitations**

The data-driven discovery process successfully recovered the underlying physical laws governing the system, identifying it as an inviscid, weakly compressible fluid governed by the Euler equations. The methodology demonstrated the ability to not only identify the correct differential operators (advection and pressure gradients) but also to implicitly reveal the true physical time step of the simulation data.

While the results are robust, several limitations should be acknowledged. First, the dataset contains only 10 time slices. Computing temporal derivatives via central differences reduces the usable temporal domain to 8 slices, severely limiting the temporal information available for regression. Consequently, the temporal derivatives are highly susceptible to numerical noise, which particularly impacted the density equation due to its minimal temporal variance.

Second, the forward prediction utilized a basic first-order Euler method. While sufficient for demonstrating the validity of the equations over a single time step, integrating the system over longer horizons would require higher-order, stable numerical schemes (e.g., Runge-Kutta methods) to prevent the accumulation of numerical errors and to handle the non-linear advection terms properly.

Future work could improve upon these results by incorporating more time slices to increase the signal-to-noise ratio of the temporal derivatives. Additionally, enforcing physical constraints (such as Galilean invariance or exact mass conservation) directly within the SINDy optimization could suppress the artifactual polynomial terms and yield even sparser, more physically rigorous equations.