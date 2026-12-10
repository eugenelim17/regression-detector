#!/usr/bin/env bash
# Turn a regressor exit code into the right kind of build failure.
#
# WHY THIS EXISTS
#
# An API 503 is infrastructure, not a quality regression, and the two must not
# arrive as the same build failure.
#
# The reason is specific to how this harness scores things. A call that never
# completes leaves the case with no response, and a case with no response fails
# every deterministic grader: `parse_valid` goes to zero, `category_match` goes
# to zero. So a provider outage does not look like a small dip - it looks like a
# total quality collapse, which is the most alarming shape a non-finding can
# take. Reported as a regression it would send someone to read a diff that
# explains nothing, and worse, it would be recorded in this project's own
# history as a quality event that never happened. The budget guard produces the
# same shape for a different reason: an aborted run graded a subset, so its
# aggregates describe a different evaluation rather than a worse one.
#
# So `regressor run` exits 3 when the measurement did not happen, separately
# from 1 when the measurement happened and the answer was bad. This script
# keeps them apart at the CI boundary:
#
#   0  the measurement happened and nothing blocked          -> continue
#   1  a real regression past a measured threshold           -> fail the build
#   3  the measurement did not happen                        -> error the job
#   *  anything else (usage, interrupt)                      -> pass it through
#
# "Fail open" here means open on the *quality question*: an outage never
# produces a regression verdict. It does not mean the job goes green - a build
# that cannot measure is not a build that passed, and saying otherwise would
# let a week of outages merge unmeasured. It errors loudly with its own code so
# a human or a retry policy can tell the difference.
set -euo pipefail

code="${1:?exit code required}"
label="${2:-regressor}"

case "$code" in
0)
  exit 0
  ;;
1)
  echo "::error title=Quality regression::${label} reported a regression past a threshold derived from the measured noise floor. Read the comparison; this is a finding about the change."
  exit 1
  ;;
3)
  echo "::error title=Measurement did not happen::${label} could not complete - a provider failure, or a budget ceiling that stopped the run partway. This is infrastructure, not a quality regression: an unanswered case fails every deterministic grader, so an outage would otherwise be reported as a total collapse. Retry the job; do not read it as a result."
  exit 3
  ;;
*)
  echo "::error title=regressor exited ${code}::${label} failed for a reason that is neither a regression nor a provider failure - usage, or an interrupt."
  exit "$code"
  ;;
esac
