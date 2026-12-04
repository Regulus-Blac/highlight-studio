"""Embed report SVGs with PNG fallbacks for older Word readers. Requires lxml."""
from pathlib import Path
import posixpath
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as ET

ROOT = Path(__file__).resolve().parents[1]
NS = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'asvg': 'http://schemas.microsoft.com/office/drawing/2016/SVG/main',
}
FIGURES = dict(zip(
    ['图1-1', '图2-1', '图3-1', '图3-2', '图3-3', '图3-4', '图3-5', '图3-6', '图3-7'],
    ['01-progress', '02-activity', '04-architecture', '05-classes', '06-crop',
     '07-frames', '08-sequence', '09-state', '10-deployment']))
SVG_EXT = '{96DAC541-7B7A-43D3-8B79-37D633B846F1}'


def embed(path):
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    document = ET.fromstring(files['word/document.xml'])
    rels = ET.fromstring(files['word/_rels/document.xml.rels'])
    types = ET.fromstring(files['[Content_Types].xml'])
    relationships = {rel.get('Id'): rel for rel in rels}
    found = set()
    for paragraph in document.xpath('//w:body/w:p', namespaces=NS):
        caption = paragraph.getnext()
        if caption is None:
            continue
        title = ''.join(caption.xpath('.//w:t/text()', namespaces=NS)).replace(' ', '')
        matches = [key for key in FIGURES if title.startswith(key)]
        if not matches:
            continue
        blips = paragraph.xpath('.//a:blip', namespaces=NS)
        if len(blips) != 1:
            raise ValueError(f'Expected one image before {title}')
        key = matches[0]
        name = FIGURES[key]
        svg_path = ROOT / 'docs/report-diagrams' / (name + '.svg')
        svg_root = ET.fromstring(svg_path.read_bytes())
        ratio = float(svg_root.get('height')) / float(svg_root.get('width'))
        for extent in paragraph.xpath('.//*[local-name()="extent" or local-name()="ext"]'):
            if extent.get('cx') and extent.get('cy'):
                extent.set('cy', str(round(int(extent.get('cx')) * ratio)))
        blip = blips[0]
        fallback = relationships[blip.get(f"{{{NS['r']}}}embed")].get('Target')
        files[posixpath.normpath('word/' + fallback)] = (ROOT / 'docs/report-diagrams' / (name + '.png')).read_bytes()
        svg_target = f'media/report-{name}.svg'
        svg_id = 'rIdReportSVG' + name.split('-')[0]
        existing = relationships.get(svg_id)
        if existing is None:
            existing = ET.SubElement(rels, f'{{{ET.QName(rels).namespace}}}Relationship')
            existing.set('Id', svg_id)
            existing.set('Type', NS['r'] + '/image')
        existing.set('Target', svg_target)
        files['word/' + svg_target] = (ROOT / 'docs/report-diagrams' / (name + '.svg')).read_bytes()
        extension_list = blip.find(f"{{{NS['a']}}}extLst")
        if extension_list is None:
            extension_list = ET.SubElement(blip, f"{{{NS['a']}}}extLst")
        for ext in list(extension_list):
            if ext.get('uri') == SVG_EXT:
                extension_list.remove(ext)
        ext = ET.SubElement(extension_list, f"{{{NS['a']}}}ext", uri=SVG_EXT)
        svg = ET.SubElement(ext, f"{{{NS['asvg']}}}svgBlip", nsmap={'asvg': NS['asvg']})
        svg.set(f"{{{NS['r']}}}embed", svg_id)
        found.add(key)
    if found != set(FIGURES):
        raise ValueError(f'Missing figures: {set(FIGURES) - found}')
    if not any(item.get('Extension') == 'svg' for item in types):
        ET.SubElement(types, f'{{{ET.QName(types).namespace}}}Default',
                      Extension='svg', ContentType='image/svg+xml')
    for name, xml in [('word/document.xml', document), ('word/_rels/document.xml.rels', rels), ('[Content_Types].xml', types)]:
        files[name] = ET.tostring(xml, encoding='UTF-8', xml_declaration=True, standalone=True)
    temporary = path.with_suffix('.svg.tmp.docx')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    temporary.replace(path)
    print(f'Embedded {len(found)} SVG diagrams with PNG fallbacks.')


if __name__ == '__main__':
    embed(ROOT / 'docs/项目报告.docx')
