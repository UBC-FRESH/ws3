import sys
sys.path.append('../ws3/')
import pytest
from ws3 import core
from ws3.forest import ForestModel, GreedyAreaSelector, Action, DevelopmentType

@pytest.fixture

def test_operate(area_selector):
    period = 10
    acode = "some_action_code"
    target_area = 1000.0  # assuming a specific target area
    mask = None  # or set a mask if required
    commit_actions = True
    verbose = False

    remaining_area = area_selector.operate(period, acode, target_area, mask, commit_actions, verbose)

    assert isinstance(remaining_area, float)  # for example, asserting the type of the return value


def test_action_initialization():
    code = "some_code"
    targetage = None
    descr = ''
    lockexempt = False
    components = [] #need to be checked
    partial = [] #need to be checked
    is_harvest = 0
    is_sticky = 0

    action = Action(code, targetage, descr, lockexempt, components, partial, is_harvest, is_sticky)

    assert action.code == code
    assert action.targetage == targetage
    assert action.descr == descr
    assert action.lockexempt == lockexempt
    assert action.components == components
    assert action.partial == partial
    assert action.is_harvest == is_harvest
    assert action.is_sticky == is_sticky
    assert action.oper_a is None
    assert action.oper_p is None
    assert action.is_compiled == False
    assert action.treatment_type is None


def test_landscape_section_decodes_cp1252_fallback(tmp_path):
    (tmp_path / 'latin1.lan').write_bytes(
        '*THEME\n; région — accusé\nAAA\n'.encode('cp1252'))
    model = ForestModel('latin1', str(tmp_path), base_year=2020)
    model.import_landscape_section()
    assert model.theme_basecodes(0) == ['aaa']


def test_landscape_section_explicit_encoding_is_strict(tmp_path):
    (tmp_path / 'latin1.lan').write_bytes(
        '*THEME\n; région\nAAA\n'.encode('cp1252'))
    model = ForestModel('latin1', str(tmp_path), base_year=2020)
    with pytest.raises(UnicodeDecodeError):
        model.import_landscape_section(encoding='utf-8')


def test_subtract_complex_yield(tmp_path):
    model = ForestModel('subtract', str(tmp_path), base_year=2020)
    dt = DevelopmentType(('sw',), model)
    model.dtypes[('sw',)] = dt
    dt.add_ycomp('a', 'yv_s', core.Curve('yv_s', points=[(0, 100), (10, 200)], type='a'))
    dt.add_ycomp('a', 'yv_g_gsepm', core.Curve('yv_g_gsepm', points=[(0, 40), (10, 60)], type='a'))
    dt.add_ycomp('c', 'yv_g_gautres', '_SUBTRACT(YV_S,YV_G_gSEPM)')
    curve = dt.ycomp('yv_g_gautres')
    assert curve.type == 'a'
    assert curve[0] == 60
    assert curve[10] == 140



