# Notes for agent sessions

This repository is a research project run by an AI agent on Samarth Sharma's brief. If you are an agent picking
the work up in a new session:

1. Fetch and check out the branch `agent-workspace` (`git fetch origin agent-workspace && git checkout
   agent-workspace`). It holds HANDOVER.md (the state of the work, the user's standing instructions and the next
   steps) and the data that `main` leaves out. Read HANDOVER.md before doing anything else.
2. Commit as `Samarth Sharma <142962370+samartho4@users.noreply.github.com>`, so the work stays on his GitHub profile.
3. Before computing any data that tests a prediction, write the prediction and its pass mark as a dated addendum in
   PREREG.md and commit it. Afterwards record the outcome in OUTCOMES.md, failures included.
4. Log every design or taste decision that the user did not specify in DECISIONS.md (what was open, what you chose,
   what else you considered), and give the user a table of them at the end of each phase.
