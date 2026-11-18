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





def test_constants_section_skips_text_and_parses_comma_decimals(tmp_path):
    (tmp_path / 'constants.con').write_text(
        'COST 12.5\n'
        'COMMA 0,5\n'
        'PARTIAL yV_S\n',
        encoding='latin-1')
    model = ForestModel('constants', str(tmp_path), base_year=2020)
    model.import_constants_section(on_invalid='skip')
    assert model.constants['cost'] == 12.5
    assert model.constants['comma'] == 0.5
    assert 'partial' not in model.constants
    assert any('PARTIAL' in warning or 'partial' in warning for warning in model.import_warnings)


def test_constants_section_text_value_raises_by_default(tmp_path):
    (tmp_path / 'constants.con').write_text('PARTIAL yV_S\n', encoding='latin-1')
    model = ForestModel('constants', str(tmp_path), base_year=2020)
    with pytest.raises(ValueError):
        model.import_constants_section()


def test_tabular_yield_resolves_constant_cells(tmp_path):
    (tmp_path / 'const_yield.con').write_text('COST 12.5\n', encoding='latin-1')
    (tmp_path / 'const_yield.yld').write_text(
        '*Y ?\n'
        '_AGE yV_S yH_S\n'
        '0 1 2\n'
        '5 #COST 4\n',
        encoding='latin-1')
    model = ForestModel('const_yield', str(tmp_path), base_year=2020)
    model.import_constants_section()
    model.import_yields_section()
    curves = dict(model.yields[0][2])
    assert curves['yv_s'][0] == 1.0
    assert curves['yv_s'][5] == 12.5
    assert curves['yh_s'][0] == 2.0
    assert curves['yh_s'][5] == 4.0


def test_row_yield_drops_undefined_constant_without_crashing(tmp_path):
    (tmp_path / 'bad_constant.yld').write_text(
        '*Y ?\n'
        'yV_S 0 #MISSING 3\n'
        'yH_S 0 1 2\n',
        encoding='latin-1')
    model = ForestModel('bad_constant', str(tmp_path), base_year=2020)
    model.import_yields_section()
    curves = dict(model.yields[0][2])
    assert 'yv_s' not in curves
    assert curves['yh_s'][0] == 1.0
    assert curves['yh_s'][10] == 2.0
    assert any('missing' in warning.lower() for warning in model.import_warnings)


def test_missing_theme_mask_code_is_warning_not_keyerror():
    model = ForestModel('mask', '/tmp', base_year=2020)
    model._themes.append({'__name__': 'theme0', 'aaa': 'aaa', 'agg': ['aaa', 'fc0017']})
    assert model.unmask(('fc0017',)) == []
    assert model._expand_theme(model._themes[0], 'agg') == ['aaa']
    assert any('fc0017' in warning for warning in model.import_warnings)


def test_yield_foreach_block_is_skipped(tmp_path):
    (tmp_path / 'foreach.yld').write_text(
        '*Y ?\n'
        '_AGE yV_S\n'
        '0 1\n'
        'FOREACH AAA IN (X,Y)\n'
        'yCout 1 #COSTAAA\n'
        'ENDFOR\n'
        '*Y ?\n'
        '_AGE yH_S\n'
        '0 2\n',
        encoding='latin-1')
    model = ForestModel('foreach', str(tmp_path), base_year=2020)
    model.import_yields_section()
    curves = dict(model.yields[-1][2])
    assert curves['yh_s'][0] == 2.0
    assert any('FOREACH' in warning for warning in model.import_warnings)
