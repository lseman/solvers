`israel.mps` is the unmodified ISRAEL continuous LP from the HiGHS test collection:

- Source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/israel.mps
- SHA-256: `09ff7b847b40ac47e23ab8925846806d76e31b65b76b98a31437d08d74e339eb`
- Dimensions read by HiGHS: 174 rows, 142 columns, 2,269 matrix nonzeros.

This fixture reproduces stalled IPM regularization and cancellation in the
signed objective-gap stopping test. Tests read the local file, solve the
reference with HiGHS, and check every original row/bound plus objective error.

`etamacro.mps` is the unmodified ETAMACRO continuous LP from the same collection:

- Source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/etamacro.mps
- SHA-256: `a6a747c2be34c316ad8444e8f333ae6395c089f27b92826b89fe380f40632037`
- Dimensions read by HiGHS: 400 rows and 688 columns.

This fixture reproduces a false `solved` status when coefficient/fixed-variable
scaling enlarges the original-row tolerance. Its regression requires row
violations at most `1e-9` in original units and checks the reference objective.

`shell.mps` is the unmodified SHELL continuous LP from the same collection:

- Source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/shell.mps
- SHA-256: `56beff764cbc65d4aed6b490189371adfb3296e022100c1ad5d222586ed3701c`
- Dimensions read by HiGHS: 536 rows and 1,775 columns.

This fixture reproduces a stalled dual residual hidden by progress in the gap.
The simplicial, supernodal, and frontal regressions retain a 250-update budget.

`perold.mps` is the unmodified PEROLD continuous LP from the same collection:

- Source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/perold.mps
- SHA-256: `15756f5247186b6a5d44ca48177028e1055748227cf90146510f09f35c14a271`
- Dimensions read by HiGHS: 625 rows, 1,376 columns, 6,018 matrix nonzeros.

This fixture reproduces inaccurate late KKT solves despite pivoted LU. The
regression requires dyadic equilibration to solve within 250 accepted updates,
checking the original rows, bounds, and independently computed objective.

`refinery.mps` is the unmodified REFINERY continuous LP from the same collection:

- Source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/refinery.mps
- SHA-256: `49f56ac2fa177f3f194d04567fa21f5a0f06de2b527d58e633da55300ef16d01`
- Dimensions read by HiGHS: 323 rows and 464 columns.

HiGHS reports this LP infeasible. Its regression verifies the returned Farkas
certificate with independent exact rational arithmetic against the original
row coefficients, row senses, and variable bounds.

`atwood0.mps` is the unmodified ATWOOD0 continuous convex QP from that collection:

- Source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/atwood0.mps
- SHA-256: `69fbfff2ecfeac043959efb241a72d51a9f3aa13191b8b542f1ca9f3b5fe65fb`
- Dimensions read by HiGHS: 2 rows and 51 columns, with a quadratic objective.

It reproduces OSQP exhausting 4,000 ADMM iterations at `1e-8` tolerances despite
having identified an active set from which polishing recovers an accurate
solution. Regression checks use the original Hessian, rows, bounds, and a
HiGHS reference objective for both QP backends.

`afiro.mps` and `adlittle.mps` are unmodified continuous LPs from the same collection:

- AFIRO source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/afiro.mps
- AFIRO SHA-256: `9cd304f02717cbd6f85068cb777b69d28539b22a4868ae0f0fb425f514f0eea5`
- ADLITTLE source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/adlittle.mps
- ADLITTLE SHA-256: `ed99da009e35279828219ff7f04a2cd4f170692bedf58f704b622338e4adc1f9`

Their zero-Hessian QP regressions exercise PIQP's signed complementarity
progress update. AFIRO also exercises the augmented Newton fallback when a
late reduced normal-matrix Cholesky factorization fails.

`afiro.mps` is the AFIRO continuous LP from the HiGHS test collection:

- Source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/afiro.mps
- SHA-256: `9cd304f02717cbd6f85068cb777b69d28539b22a4868ae0f0fb425f514f0eea5`

It reproduces PIQP penalty collapse when complementarity increases during
an infeasible-start step. AFIRO additionally exercises the augmented Newton
solve after loss of definiteness in the reduced normal matrix.

`adlittle.mps` is the ADLITTLE continuous LP from the HiGHS test collection:

- Source: https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/adlittle.mps
- SHA-256: `ed99da009e35279828219ff7f04a2cd4f170692bedf58f704b622338e4adc1f9`

It reproduces PIQP penalty collapse when complementarity increases during
an infeasible-start step. AFIRO additionally exercises the augmented Newton
solve after loss of definiteness in the reduced normal matrix.
