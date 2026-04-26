# Reset Decision — 2026-04-16

## Decision
As of April 16, 2026, we reset research state to **Test 1 PASS** as the only locked valid result.

## Why reset
Post-Test-1 experiments (Test 2, Test 2b, Test 3) produced a confusing governance state (mixed readiness vs final-validity interpretation, dependency boundary ambiguity, and non-final artifact usage).  
To restore clarity and reproducibility, we freeze at last known good state.

## Locked valid state
- **Test 1 (OFI validity): PASS**
- This is the only accepted baseline for next planning.

## Invalidated for final decision (archived, not deleted)
- Test 2 outputs
- Test 2b outputs
- Test 3 outputs (including readiness/eval artifacts produced without fully locked external-baseline governance)

## Operational rules after reset
1. One test = one contract = one verdict.
2. Every test must be standalone in artifacts and pass/fail decision.
3. Dependencies from previous tests are allowed only as explicit input contracts.
4. No synthetic/proxy artifact may be used as final decision evidence unless explicitly declared by contract.

## Next step
Create a new clean plan document (`docs/TEST_PLAN_V2.md`) before running any new experiment.