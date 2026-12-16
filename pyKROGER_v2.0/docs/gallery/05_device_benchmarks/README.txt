5. Device benchmarks
--------------------

Before trusting D3RP with mobile defects in a device, check it on devices
whose answers are known in closed form.  These examples use a made-up
semiconductor (``pykroger.d3rp.hypothetical_ab``: band gap 2 eV, no mobile
defects, round-number parameters) so that every input of the textbook
formulas is known exactly, and compare currents, voltages, fields and
capacitances with the published results they come from.

**MOS capacitors are not covered yet.**  An MOS capacitor needs an insulator
layer (the oxide) between the gate and the semiconductor, with its own
permittivity and no carriers.  In D3RP every layer of a wafer is the same
material and only the doping and defect totals differ between layers, so
there is no way to build an MOS capacitor today.  This section will get an
MOS benchmark when insulator layers are added.
