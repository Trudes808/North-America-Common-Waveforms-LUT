"""North America Common Waveforms LUT.

    stage1_lut      look-up: measure an emission's parameters, match them against the waveform library
    stage2_verify   signature verification: sync words, pilots, timing and rates of one candidate waveform
    stage3_demod    demodulate and decode; an integrity check that passes confirms the identification
"""
__version__ = "0.3.0"
