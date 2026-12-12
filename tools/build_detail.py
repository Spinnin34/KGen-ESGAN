"""Build the detail profiles from the 0.1.0 networks using ONNX opset 17."""
from pathlib import Path
import sys
import onnx
from onnx import compose, helper as h, TensorProto as tp

def build(source, name, share, boost, output):
    nodes, weights = [], []
    def scalar(key, value):
        weights.append(h.make_tensor(key, tp.FLOAT, [], [value]))
    def op(kind, inputs, key, **attrs):
        nodes.append(h.make_node(kind, inputs, [key], **attrs))
        return key
    scalar("zero", 0.)
    scalar("one", 1.)
    scalar("gain", boost)
    scalar("floor", -0.042)
    scalar("limit", 0.042)
    for branch, model, factor in [('base', name, 1-share), ('detail','SPAN-JPEG_x4',share)]:
        net=compose.add_prefix(onnx.load(source/(model+'.onnx')),branch+'_')
        assert net.opset_import[0].version == 17
        for node in net.graph.node:
            for i, key in enumerate(node.input):
                if key == net.graph.input[0].name:
                    node.input[i]='rgb'
            nodes.append(node)
        weights.extend(net.graph.initializer)
        scalar(branch+'Mix', factor)
        clipped=op('Clip',[net.graph.output[0].name,'zero','one'],branch+'Clip')
        op('Mul',[clipped,branch+'Mix'],branch)
    op('Add',['base','detail'],'merged')
    weights.append(h.make_tensor('luma',tp.FLOAT,[1,3,1,1],[0.2126,0.7152,0.0722]))
    op('Conv',['merged','luma'],'y',kernel_shape=[1,1])
    op('AveragePool',['y'],'smooth',kernel_shape=[5,5],pads=[2]*4,count_include_pad=0)
    op('Sub',['y','smooth'],'high')
    op('Mul',['high','gain'],'sharpen')
    op('Clip',['sharpen','floor','limit'],'bounded')
    op('Add',['merged','bounded'],'enhanced')
    op('Clip',['enhanced','zero','one'],'result')
    def info(key):
        return h.make_tensor_value_info(key,tp.FLOAT,[1,3,key+'H',key+'W'])
    graph=h.make_graph(nodes,name,[info('rgb')],[info('result')],weights)
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',17)],ir_version=8,producer_name='KGen')
    onnx.checker.check_model(model)
    onnx.save(model,output/(name+'.onnx'))

if __name__=='__main__':
    for folder in ['models','fp16']:
        source=Path(sys.argv[1])/folder
        output=Path(sys.argv[2])/folder
        assert source.resolve()!=output.resolve()
        output.mkdir(exist_ok=True,parents=True)
        for args in [('KGen-Portrait_x4',0.61,0.46),('KGen-AnimeRefined_x4',0.74,0.34),('KGen-Photo_x4',0.70,0.42)]:
            build(source,*args,output)
