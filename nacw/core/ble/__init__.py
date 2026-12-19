"""Bluetooth LE above the PHY: advertising PDUs, AD structures and the beacon / tracker formats carried in them.

    from nacw.core.ble import adv_data, families
    pdu = adv_data.parse_pdu(pdu_bytes)            # PDU type, TxAdd, AdvA, address type, AD structures
    fams = families.classify(pdu.ad)               # [Family(name, kind, identifier, detail)]

Pure host code on bytes (the bits come from the bluetooth_le receiver, CRC-24 already checked). Nothing raises on
malformed data: a broken AD structure ends the list and sets `malformed`.
"""
