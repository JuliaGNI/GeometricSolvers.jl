- **The batched `ComplexF32` kernel of `Newton` with `BroydenUpdate(2)` and an AD Jacobian compiles
  on Metal again.** The static AD Jacobian checks each entry for a non-finite residual value, and
  with these checks the kernel of `solve_batch!(X, prob, method, P)` failed with "Compilation to
  native code failed". A complex static Jacobian now checks the whole residual once and runs the
  checks per entry only where that check fails, and its values do not change. The static AD Jacobian
  also allocates nothing of its own where the residual returns an `MVector`.
