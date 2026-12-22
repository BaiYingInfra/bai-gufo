# JSON parsing out of line

`bainova::json::parse` (`src/core/json.hpp`, reached through `bainova/ext/json.hpp`)
is no longer an inline function; Bainova defines it. It keeps its declaration,
the text it accepts, the values and number tokens it returns and its error
messages. Besides `std::runtime_error` on malformed input and
`std::bad_alloc`, it may now throw `std::logic_error` on a parser bug.

Compatibility: source compatible after rebuilding. Extension modules resolve
`parse` from the Bainova executable; executables link it through
`bainova_ext_runtime` or `bainova_ext_core`.
