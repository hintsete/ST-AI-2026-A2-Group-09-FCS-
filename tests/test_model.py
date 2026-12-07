from fcs.model import EXPECTED_PARAMETER_COUNT, create_model, parameter_count


def test_expected_parameter_count() -> None:
    assert parameter_count(create_model()) == EXPECTED_PARAMETER_COUNT == 222_078
