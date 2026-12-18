Benchmarks
==========

How close KROGER comes to answers known in closed form and to published
results.  A simulation is only useful if its numbers can be trusted, so
each solver is tested on problems whose answer is known independently.

Each page sets up one problem, solves it and plots the difference.  The
device problems use a made-up semiconductor, AB
(``pykroger.d3rp.hypothetical_ab``: band gap 2 eV, round-number
parameters), so that every input of the textbook formula is known exactly.
