#=----------------------------------------------------------------------------
  PROBLEM  Optimal control with a quadratic terminal cost (Example 4).

      minimize   −x₁(T) + x₂(T)²
      subject to x₁' = x₂,  x₂' = u,  x(0) = 0,  −1 ≤ u(t) ≤ 1,  T = 2.

  Reference: B. Tan, X. Qin, J.-C. Yao, J. Global Optim. 82 (2022) 523–557,
  Section 5, Example 5.3.

  Discretization (N equal intervals, h = T/N):
    - piecewise-constant control u = (u_1, ..., u_N);
    - forward Euler for the state, the discrete adjoint for the gradient;
    - control space R^N with the weighted inner product ⟨u, v⟩_h = h Σ uᵢvᵢ
      and norm ‖u‖_h = √h ‖u‖₂ (a discrete L² norm).

  As a variational inclusion 0 ∈ A(u) + B(u):
      B(u) = gradient of the objective in the inner product ⟨·,·⟩_h
      A    = normal cone of the box [−1, 1]^N
      J(v, λ) = projection onto [−1, 1]^N (for every λ > 0)

  Lipschitz constant of B (in ‖·‖_h):  L = 2T = 4.
  The continuous solution is u = 1 on [0, 1.2) and u = −1 on [1.2, 2];
  it is a reference, not the exact solution of the discrete problem.

  Functions:
    make_problem(N)          (prob, data)
    control_state(u, h)      Euler state, 2 × (N+1), including x(0) = 0
    control_objective(u, h)  −x₁(T) + x₂(T)²
----------------------------------------------------------------------------=#


"""
    control_state(u, h) -> state

Forward Euler trajectory: state[:, j+1] from state[:, j] and u[j];
state[:, 1] = 0 is the initial state.
"""
function control_state(u, h)
    N = length(u)
    state = zeros(2, N + 1)
    for j in 1:N
        state[1, j+1] = state[1, j] + h * state[2, j]
        state[2, j+1] = state[2, j] + h * u[j]
    end
    return state
end


"""
    control_objective(u, h) -> −x₁(T) + x₂(T)²
"""
function control_objective(u, h)
    state = control_state(u, h)
    return -state[1, end] + state[2, end]^2
end


# Gradient in the weighted inner product ⟨·,·⟩_h, by the discrete adjoint
# (costate) run backwards from the terminal condition.
function control_gradient(u, h)
    N = length(u)
    state = control_state(u, h)
    costate = zeros(2, N + 1)
    costate[1, N+1] = -1                       # ∂(terminal cost)/∂x₁
    costate[2, N+1] = 2 * state[2, N+1]        # ∂(terminal cost)/∂x₂
    for j in N:-1:1
        costate[1, j] = costate[1, j+1]
        costate[2, j] = costate[2, j+1] + h * costate[1, j+1]
    end
    return costate[2, 2:N+1]
end


"""
    make_problem(N) -> (prob, data)

Discrete optimal control problem with N control intervals.
"""
function make_problem(N::Int)
    T = 2.0
    h = T / N

    B(u)    = control_gradient(u, h)
    J(v, λ) = clamp.(v, -1.0, 1.0)              # projection onto [−1, 1]^N

    prob = Problem(name  = "Optimal control (N=$N)",
                   B     = B,
                   J     = J,
                   inner = (u, v) -> h * dot(u, v),        # ⟨u, v⟩_h
                   norm  = u -> sqrt(h) * norm(u))          # ‖u‖_h

    state_time   = collect(0:N) .* h                        # t_0, ..., t_N
    control_time = state_time[1:N]                          # start of each interval
    reference    = [t < 1.2 ? 1.0 : -1.0 for t in control_time]

    data = (N = N, T = T, h = h, L = 2T, state_time = state_time,
            control_time = control_time, reference_control = reference)
    return prob, data
end
