"""Accept only the expected projection failures and passing square controls."""

import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
assert len(cases) == 11
for case in cases:
    assert case.find("error") is None and case.find("skipped") is None
    failure = case.find("failure")
    if case.attrib["name"].endswith(("[16-gmlp]", "[16-amlp]")):
        assert failure is None, case.attrib["name"]
    else:
        assert failure is not None, case.attrib["name"]
        assert "gate = F.linear(" in failure.text
        message = failure.attrib["message"]
        assert "shapes cannot be multiplied" in message or "dimensions of batch2" in message
print("Confirmed 9 projection shape failures and 2 passing square controls on the base.")
