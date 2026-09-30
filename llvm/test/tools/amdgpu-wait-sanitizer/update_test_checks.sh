#!/bin/bash
set -e
if [ $# -lt 1 ]; then
    echo "Usage: WAIT_SANITIZER=<path/to/amdgpu-wait-saznitizer> $(basename ${0}) <test1.s> [<test2.s>] [...]"
    exit 1
fi
if [ "${WAIT_SANITIZER}" == "" ]; then
   echo "WAIT_SANITIZER env variable not set!"
   exit 1
fi
WAIT_SANITIZER=${WAIT_SANITIZER/#\~/$HOME}
if [ ! -x ${WAIT_SANITIZER} ]; then
    echo "WAIT_SANITIZER at '${WAIT_SANITIZER}' not found or not executable!"
    exit 1
fi

echo "WAIT_SANITIZER=${WAIT_SANITIZER}"
for test_file in ${@}; do
    echo ${test_file}
    run_line=$(cat ${test_file} | grep '^; *RUN: *' \
                   | sed 's/^; *RUN: *//' \
                   | sed "s|amdgpu-wait-sanitizer |${WAIT_SANITIZER} |g" \
                   | sed "s|%s|${test_file}|g" \
                   | sed 's/| *FileCheck.*$//' \
            )
    echo ${run_line}
    # Get the Expected output.
    expected_output=/tmp/expected_output
    eval "${run_line} 2> ${expected_output}"
    # Prefix with '; CHECK:'.
    expected_output_with_checks=/tmp/expected_output_with_checks
    cat ${expected_output} | sed 's/^\(.*\)/; CHECK: \1/' > ${expected_output_with_checks}
    # Now create a new updated test.
    updated_test=/tmp/updated_test
    #   First copy the contents of the test without the CHECK: lines.
    cat ${test_file} | sed '/^; *CHECK: .*/d' > ${updated_test}
    #   Next append the CHECKs.
    cat ${expected_output_with_checks} >> ${updated_test}
    # Overwrite the test with the new one.
    cp ${updated_test} ${test_file}
done
