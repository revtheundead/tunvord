#!/bin/sh
# Runs every libFuzzer target for a short time (20 s each by default) from its committed seed
# corpus. Build them first with the clang-fuzz preset. New inputs go to a scratch folder, so the
# committed corpora stay as they are; a crash leaves its input in the current directory.
#
#   scripts/fuzz_smoke.sh [seconds]
set -eu
seconds=${1:-20}
build=build/clang-fuzz/tests/fuzz
corpus=tests/fuzz/corpus
httplib_corpus=.cache/fetchcontent/httplib-src/test/fuzzing/corpus
work=$(mktemp -d)
status=0
for target in gguf tokenizer template request probe policy behaviour control_vector httplib_server httplib_header_parser httplib_multipart_parser; do
  seeds=$corpus/$target
  [ "$target" = httplib_server ] && seeds=$httplib_corpus
  mkdir -p "$work/$target"
  set -- "$work/$target"
  [ -d "$seeds" ] && set -- "$@" "$seeds"
  echo "== $target ($seconds s)"
  if ! "$build/${target}_fuzz" -max_total_time="$seconds" -timeout=10 -rss_limit_mb=2048 -print_final_stats=1 "$@" \
      2>"$work/$target.log"; then
    status=1
    tail -40 "$work/$target.log"
  else
    grep -E "stat::number_of_executed_units|cov:" "$work/$target.log" | tail -2
  fi
done
exit $status
