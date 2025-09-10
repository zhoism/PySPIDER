# PySPIDER Regression Engine: Deep Technical Analysis

## Overview

This document provides a comprehensive technical analysis of the PySPIDER regression engine, focusing on the sparse regression algorithms, equation discovery workflow, and the mathematical foundations that enable automatic discovery of governing equations from data.

## Table of Contents

1. [Regression Architecture](#regression-architecture)
2. [Core Components](#core-components)
3. [Sparse Regression Algorithms](#sparse-regression-algorithms)
4. [Equation Discovery Workflow](#equation-discovery-workflow)
5. [Mathematical Foundations](#mathematical-foundations)
6. [Implementation Details](#implementation-details)
7. [Modification Points](#modification-points)

## Regression Architecture

### High-Level Flow

```
Data → Library Generation → Matrix Construction → Sparse Regression → Equation Discovery
```

The regression engine operates on the fundamental problem: **Find sparse solutions to Θξ = 0**, where:
- **Θ** (Theta): Library matrix of integrated terms
- **ξ** (Xi): Sparse coefficient vector
- **0**: Target (homogeneous regression)

### Key Design Principles

1. **Modularity**: Each component (Scaler, Initializer, ModelIterator, Threshold) handles a specific aspect
2. **Flexibility**: Multiple algorithms and strategies can be mixed and matched
3. **Robustness**: Handles edge cases, numerical stability, and convergence issues
4. **Extensibility**: Easy to add new regression methods or modify existing ones

## Core Components

### 1. Scaler Class (`sparse_reg_bf.py`)

**Purpose**: Handles data preprocessing, normalization, and scaling.

#### Key Methods:
```python
def scale_theta(self, theta):
    # Nondimensionalize columns by characteristic sizes
    for term in range(len(self.char_sizes)):
        theta[:, term] /= self.char_sizes[term]
    
    # Apply row normalization if specified
    if self.unit_rows:
        for row in range(h):
            theta[row, :] /= (np.linalg.norm(theta[row, :])/np.sqrt(w))
```

#### Critical Parameters:
- `char_sizes`: Characteristic magnitudes for each library term
- `row_norms`: Desired row normalization factors
- `unit_rows`: Whether to normalize rows to unit magnitude
- `train_fraction`: Fraction of data for training (test-train split)

#### Modification Points:
- **Custom Scaling**: Implement domain-specific normalization strategies
- **Adaptive Scaling**: Dynamic scaling based on data characteristics
- **Robust Scaling**: Handle outliers and extreme values

### 2. Initializer Class (`sparse_reg_bf.py`)

**Purpose**: Determines the initial guess for the sparse solution.

#### Methods:

##### Combinatorial Initialization
```python
def make_model(self, theta, verbose):
    if self.method == 'combinatorial':
        # Try all combinations of start_k terms
        combos = combinations(inds, self.start_k)
        for combo in combos:
            xi_try = solve(theta, combo, self.inhomog_col)
            lambd = np.linalg.norm(theta @ xi_try)
            if lambd < best_lambd:
                best_lambd = lambd
                xi = xi_try
```

##### Power Method Initialization
```python
elif self.method == 'power':
    sigma_in = theta.T @ theta 
    xi, mu, it = TInvPower(sigma_in, self.start_k, mu0=None, verbose=False)
```

#### Modification Points:
- **Custom Initialization**: Implement domain-specific initial guesses
- **Multi-Start**: Try multiple initialization strategies
- **Prior Knowledge**: Incorporate physical constraints or known terms

### 3. ModelIterator Class (`sparse_reg_bf.py`)

**Purpose**: Implements the iterative refinement of sparse solutions.

#### Core Algorithm:
```python
def get_next(self, theta, xi, verbose, represent=None):
    if self.direction == "forward":
        ind = self.drop(theta, xi, verbose, represent)  # Remove term
        self.terms.remove(ind)
        self.k -= 1
    else:
        ind = self.pick(theta, xi, verbose, represent)  # Add term
        self.terms.append(ind)
        self.k += 1
    
    xi = solve(theta, self.terms, self.inhomog_col)
    return xi, lambd, self.k
```

#### Term Selection Strategies:

##### Dropping Terms (Forward Direction)
```python
def drop(self, theta, xi, verbose, represent):
    s = np.zeros(shape=(len(self.terms), 1))
    for i, ind in enumerate(self.terms):
        terms_copy = self.terms.copy()
        terms_copy.remove(ind)
        s[i] = smallest_sv(theta, terms_copy, value=True)
    best = self.terms[np.argmin(s)]
    return best
```

##### Adding Terms (Backward Direction)
```python
def pick(self, theta, xi, verbose, represent):
    other_terms = self.other_terms(w)
    s = np.zeros(shape=(w-len(self.terms), 1))
    for i, ind in enumerate(other_terms):
        terms_copy = self.terms.copy()
        terms_copy.append(ind)
        s[i] = smallest_sv(theta, terms_copy, value=True)
    best = other_terms[np.argmin(s)]
    return best
```

#### Modification Points:
- **Custom Scoring**: Implement different term selection criteria
- **Parallel Evaluation**: Evaluate multiple term additions/removals simultaneously
- **Constraint Handling**: Enforce physical constraints during iteration

### 4. Threshold Class (`sparse_reg_bf.py`)

**Purpose**: Determines the optimal sparsity level (number of terms).

#### Selection Methods:

##### Jump Criterion
```python
def select_model(self, lambdas, theta, lambda1, verbose):
    if self.type == 'jump':
        jumps = lambdas[:-1]/lambdas[1:]
        i = len(lambdas)-1
        while ((jumps[i-1]<self.gamma or lambdas[i-1]<self.delta) and i>0):
            i -= 1
        return i
```

##### Information Criteria
```python
elif self.type == 'information':
    ics = [self.information_criterion(lambd, i+1, h) 
           for i, lambd in enumerate(lambdas)]
    opt_i = np.argmin(ics)
    return opt_i
```

#### Modification Points:
- **Custom Criteria**: Implement domain-specific model selection
- **Cross-Validation**: Use k-fold validation for model selection
- **Bayesian Methods**: Implement Bayesian model selection

## Sparse Regression Algorithms

### 1. TInvPower Algorithm (`TInvPower.py`)

**Purpose**: Truncated Inverse Power Method for finding sparse eigenvectors.

#### Algorithm:
```python
def TInvPower(A, k, x0=None, mu0=None, tol=1e-12, exact=True, fixed_mu=True, max_iter=50):
    # Initialize
    x = x0 if x0 is not None else smallest_eig(A)
    mu = mu0 if mu0 is not None else x.T @ A @ x
    
    while update_size > tol and it < max_iter:
        # Rayleigh iteration
        y = np.linalg.solve(A - mu * np.eye(w), x)
        
        # Truncate to k largest components
        inds = np.argpartition(np.abs(y), -k)[-k:]
        
        if exact:
            y = solve_ATA(A, inds, forced_col)  # Exact solution
        else:
            y = keep_inds(y, inds)  # Hard thresholding
        
        y /= np.linalg.norm(y)
        
        if not fixed_mu:
            mu = y.T @ A @ y  # Update eigenvalue estimate
        
        update_size = min(np.linalg.norm(y - x), np.linalg.norm(y + x)) / np.linalg.norm(y)
        x = y
        it += 1
    
    return x, mu, it
```

#### Key Features:
- **Truncation**: Keeps only k largest components
- **Exact vs Approximate**: Can solve subsystem exactly or use hard thresholding
- **Adaptive Eigenvalue**: Can update eigenvalue estimate or keep fixed
- **Convergence Control**: Tolerances and iteration limits

#### Modification Points:
- **Different Truncation**: Implement soft thresholding or other sparsity methods
- **Convergence Acceleration**: Use acceleration techniques like Anderson mixing
- **Parallel Implementation**: Parallelize across multiple k values

### 2. Sparse Regression Utilities (`sr_utils.py`)

#### Smallest Singular Value/Vector
```python
def smallest_sv(A, inds=None, value=False):
    if inds is None:
        U, Sigma, V = np.linalg.svd(A, full_matrices=True)
    else:
        U, Sigma, V = np.linalg.svd(A[:, inds], full_matrices=True)
    
    if value:
        return Sigma[-1]  # Smallest singular value
    else:
        return V[:, -1]   # Smallest singular vector
```

#### Exact Subsystem Solution
```python
def solve_ATA(A, inds, inhomog_col=None):
    w = A.shape[1]
    x = np.zeros(shape=(w,))
    inds = list(inds)
    
    if inhomog_col is None:
        x[inds] = smallest_eig(A[np.ix_(inds, inds)])
    else:
        # Handle inhomogeneous case
        inds_minus_b = inds.copy()
        inds_minus_b.remove(inhomog_col)
        ATA = A[np.ix_(inds_minus_b, inds_minus_b)]
        ATb = A[np.ix_(inds_minus_b, [inhomog_col])]
        x[inds_minus_b] = np.linalg.solve(ATA, ATb)[:, 0]
        x[inhomog_col] = -1
    
    return x
```

## Equation Discovery Workflow

### 1. Library Generation (`identify_models.py`)

#### Process:
```python
def identify_equations(lib_object, reg_opts, print_opts=None, threshold=1e-5, 
                      min_complexity=1, max_complexity=None, max_equations=99):
    equations = []
    lambdas = []
    reg_results = []
    derived_eqns = {}
    
    for complexity in range(min_complexity, max_complexity + 1):
        while len(equations) < max_equations:
            # Select terms of current complexity
            selection = [(term, i) for (i, term) in enumerate(library) 
                        if term.complexity <= complexity and term not in excluded_terms_copy]
            
            if len(selection) == 0:
                break
            
            sublibrary = [s[0] for s in selection]
            inds = [s[1] for s in selection]
            
            # Run sparse regression
            reg_opts['scaler'].reset_inds(inds)
            reg_opts['term_names'] = sublibrary
            eq, res, test_res, reg_result = make_equation_from_Xi(
                sparse_reg_bf(Q, **reg_opts), library, threshold)
            
            if res > threshold:
                break
            
            equations.append(eq)
            lambdas.append(res)
            reg_results.append(reg_result)
            
            # Infer derived equations
            for new_eq in infer_equations(eq, primes, lib_max_complexity):
                lhs, rhs = new_eq.eliminate_complex_term()
                excluded_terms_copy.add(lhs)
                derived_eqns[eq_str].append(new_eq)
    
    return equations, lambdas, reg_results, derived_eqns, excluded_terms_copy
```

### 2. Equation Inference (`identify_models.py`)

#### Derivative Inference:
```python
def infer_equations(equation, primes, max_complexity, complexity=None):
    if complexity is None:
        complexity = max([term.complexity for term in equation.terms])
    
    if complexity > max_complexity:
        return
    
    # Generate all contractions
    yield from get_all_contractions(equation)
    
    if complexity == max_complexity:
        return
    
    # Take time and space derivatives
    eq_dt = dt_fun(equation)
    eq_dx = dx_fun(equation)
    yield from infer_equations(eq_dt, primes, max_complexity, complexity=complexity+1)
    yield from infer_equations(eq_dx, primes, max_complexity, complexity=complexity+1)
    
    # Multiply by primes
    rem_complexity = max_complexity - complexity
    for prime in primes:
        if prime.complexity <= rem_complexity:
            yield from infer_equations(prime * equation, primes, max_complexity,
                                     complexity=complexity+prime.complexity)
```

### 3. Interleaved Discovery (`identify_models.py`)

#### Multi-Rank Processing:
```python
def interleave_identify(lib_objects, reg_opts_list, print_opts=None, threshold=1e-5):
    equations = []
    lambdas = []
    reg_results = []
    derived_eqns = {irrep: dict() for irrep in irreps}
    excluded_terms = {irrep: set() for irrep in irreps}
    
    for complexity in range(min_complexity, max_complexity + 1):
        for lib_object, reg_opts in zip(lib_objects, reg_opts_list):
            irrep = lib_object.irrep
            print("--- WORKING ON LIBRARY WITH IRREP", irrep, "AT COMPLEXITY", complexity, '---')
            
            eqs_i, lbds_i, rrs_i, der_eqns_i, exc_terms_i = identify_equations(
                lib_object, reg_opts, print_opts=print_opts, threshold=threshold,
                min_complexity=complexity, max_complexity=complexity,
                max_equations=max_equations, timed=timed,
                excluded_terms=excluded_terms[irrep], experimental=experimental, 
                report_accuracy=report_accuracy, primes=primes)
            
            equations += eqs_i
            lambdas += lbds_i
            reg_results += rrs_i
            
            # Update excluded terms based on symmetry
            match lib_object.irrep:
                case int() | FullRank():
                    # These implications are always true
                    for new_irrep in irreps:
                        derived_eqns[new_irrep].update({eq: [eq_imp for eq_imp in eqs_imp 
                                                           if eq_imp.rank==new_irrep.rank] 
                                                      for eq, eqs_imp in der_eqns_i.items()})
                        excluded_terms[new_irrep].update([term for term in exc_terms_i 
                                                        if term.rank==new_irrep.rank])
                case Antisymmetric() | SymmetricTraceFree():
                    # These implications depend on specific symmetry
                    derived_eqns[irrep].update({eq: [eq_imp for eq_imp in eqs_imp 
                                                   if eq_imp.rank==irrep.rank]
                                              for eq, eqs_imp in der_eqns_i.items()})
                    excluded_terms[irrep].update([term for term in exc_terms_i 
                                                if term.rank==irrep.rank])
    
    return equations, lambdas, reg_results, derived_eqns, excluded_terms
```

## Mathematical Foundations

### 1. Sparse Regression Problem

The core mathematical problem is:
```
min ||Θξ||₂ subject to ||ξ||₀ ≤ k
```

Where:
- `||·||₂` is the L2 norm
- `||·||₀` is the L0 norm (number of non-zero elements)
- `k` is the desired sparsity level

### 2. Library Matrix Construction

For each integration domain and weight function:
```
Θ[i,j] = ∫ w(x,t) · T_j(x,t) dx dt
```

Where:
- `w(x,t)` is the weight function
- `T_j(x,t)` is the j-th library term
- Integration is over the domain

### 3. Characteristic Scaling

Each library term is scaled by its characteristic magnitude:
```
Θ̃[i,j] = Θ[i,j] / s_j
```

Where `s_j` is the characteristic size of term j, computed as:
```
s_j = ∏_{primes in term} (scale_factor / correlation_length^derivative_order)
```

### 4. Residual Computation

Different residual types are supported:

#### Matrix Relative Residual
```
r = ||Θξ||₂ / ||Θ||_F
```

#### Hybrid Residual
```
r = ||Θξ||₂ / ||Θ[:,support]||_F
```

#### Dominant Balance Residual
```
r = ||Θξ||₂ / max_j(||Θ[:,j] * ξ[j]||₂)
```

## Implementation Details

### 1. Parallel Processing

#### Continuous Systems
```python
def continuous_parallel_domain_task(domain):
    dataset = worker_dataset
    irrep = worker_current_irrep
    by_parts = worker_by_parts
    debug = worker_debug
    
    domain_results_dict = defaultdict(float)
    
    for t, w, term, tensor_weight in dataset.integrated_terms_tuples:
        if w.scale == 0:
            continue
        value = dataset.eval_on_domain(t, w, domain)
        key = term, tensor_weight
        domain_results_dict[key] += value
    
    return domain, domain_results_dict
```

#### Discrete Systems
```python
def discrete_parallel_domain_task(domain):
    # Similar structure but handles coarse-graining
    # and rho statistics computation
    domain_results_dict = defaultdict(float)
    rho_std_for_domain = None
    
    # ... evaluation logic ...
    
    # Compute rho standard deviation for this domain
    if dataset.cleanup_cache and dataset.field_dict is not None:
        for key in dataset.field_dict.keys():
            if len(key) == 2 and key[1] == domain:
                prime = key[0]
                if hasattr(prime, '__str__') and 'ρ' == str(prime):
                    rho_data = dataset.field_dict[key]
                    rho_std_for_domain = np.std(rho_data)
                    break
    
    return domain, domain_results_dict, rho_std_for_domain
```

### 2. Memory Management

#### Cache Cleanup
```python
# Free up memory by removing cached field_dict entries
keys_to_remove = [key for key in dataset.field_dict.keys() 
                 if len(key) == 2 and key[1] == domain]
for key in keys_to_remove:
    del dataset.field_dict[key]
```

#### Rho Statistics
```python
# Store rho standard deviations for later use
if rho_stds:
    self.rho_domain_stds = rho_stds
```

### 3. Numerical Stability

#### QR Decomposition
```python
# Improve conditioning
theta = np.linalg.qr(theta, mode='r')
theta_test = np.linalg.qr(theta_test, mode='r') if h_test > 0 else None
```

#### Singular Value Handling
```python
try:
    y = np.linalg.solve(A - mu * np.eye(w), x)
except:
    return x, mu, it  # Exit early due to singular matrix
```

## Modification Points

### 1. Algorithm Modifications

#### Custom Initialization
```python
class CustomInitializer(Initializer):
    def make_model(self, theta, verbose):
        # Implement domain-specific initialization
        # e.g., use physical constraints, prior knowledge
        pass
```

#### Custom Term Selection
```python
class CustomModelIterator(ModelIterator):
    def drop(self, theta, xi, verbose, represent):
        # Implement custom term dropping criteria
        # e.g., physical significance, numerical stability
        pass
    
    def pick(self, theta, xi, verbose, represent):
        # Implement custom term addition criteria
        # e.g., information gain, physical relevance
        pass
```

#### Custom Scaling
```python
class CustomScaler(Scaler):
    def scale_theta(self, theta):
        # Implement custom normalization
        # e.g., robust scaling, adaptive scaling
        pass
```

### 2. Regression Method Modifications

#### New Sparse Regression Algorithm
```python
def custom_sparse_regression(theta, scaler, initializer, model_iterator, threshold):
    # Implement new regression method
    # e.g., LASSO, Elastic Net, Group LASSO
    pass
```

#### Custom TInvPower Variant
```python
def custom_TInvPower(A, k, x0=None, mu0=None, **kwargs):
    # Implement modified power method
    # e.g., with different truncation, acceleration
    pass
```

### 3. Equation Discovery Modifications

#### Custom Inference Rules
```python
def custom_infer_equations(equation, primes, max_complexity):
    # Implement domain-specific inference rules
    # e.g., conservation laws, symmetry constraints
    pass
```

#### Custom Model Selection
```python
class CustomThreshold(Threshold):
    def select_model(self, lambdas, theta, lambda1, verbose):
        # Implement custom model selection
        # e.g., cross-validation, Bayesian criteria
        pass
```

### 4. Performance Optimizations

#### Parallel Regression
```python
def parallel_regression(lib_objects, reg_opts_list, **kwargs):
    # Implement parallel regression across irreps
    # or multiple initialization strategies
    pass
```

#### Adaptive Complexity
```python
def adaptive_complexity_selection(library, data_quality):
    # Dynamically adjust complexity based on data
    # e.g., noise level, data size, convergence
    pass
```

### 5. Domain-Specific Extensions

#### Physical Constraints
```python
class PhysicsConstrainedRegression:
    def __init__(self, conservation_laws, symmetry_constraints):
        self.conservation_laws = conservation_laws
        self.symmetry_constraints = symmetry_constraints
    
    def apply_constraints(self, xi, theta):
        # Enforce physical constraints during regression
        pass
```

#### Multi-Scale Analysis
```python
class MultiScaleRegression:
    def __init__(self, scales):
        self.scales = scales
    
    def hierarchical_regression(self, data, scales):
        # Implement multi-scale equation discovery
        pass
```

## Conclusion

The PySPIDER regression engine is a sophisticated, modular system designed for automatic discovery of governing equations from data. Its key strengths are:

1. **Modularity**: Each component can be modified independently
2. **Flexibility**: Multiple algorithms and strategies available
3. **Robustness**: Handles numerical challenges and edge cases
4. **Extensibility**: Easy to add new methods or constraints

The system provides numerous modification points for researchers to:
- Implement domain-specific algorithms
- Add physical constraints
- Optimize performance
- Extend functionality

This architecture enables rapid prototyping and testing of new sparse regression methods while maintaining the core equation discovery workflow.
