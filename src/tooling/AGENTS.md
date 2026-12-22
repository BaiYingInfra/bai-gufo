# Tooling

`src/tooling/` holds code that is not in the serving path: the evaluation
harness (`eval/`, the Rust crate `bainova-eval` behind `bainova eval`) and the logit
comparison helpers used by model tests (`logit_compare/`). Nothing in
`src/runtime/`, `src/serving/` or the public extension API depends on it.

```sh
cargo test -p bainova-eval
ctest --preset cpu-test -R '^(eval_http_test|http_client_parity_test)$' --output-on-failure
```
