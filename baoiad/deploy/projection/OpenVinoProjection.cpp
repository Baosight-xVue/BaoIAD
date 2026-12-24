// SPDX-License-Identifier: Apache-2.0
#include "FusedProjection.hpp"
#include <openvino/core/extension.hpp>
#include <openvino/core/op_extension.hpp>
#include <openvino/op/op.hpp>

namespace {
class FusedProjection final : public ov::op::Op {
    int64_t stride_=1, pad_=0, has_bias_=0;
    baoiad::Geometry dims() const {
        const auto xs=get_input_shape(0), ws=get_input_shape(1), bs=get_input_shape(2);
        for (auto& arr : {xs,ws,bs}) for (auto a : arr)
            if (a==0 || a>INT32_MAX) throw std::invalid_argument("Invalid projection input dimension");
        if (xs.size()!=4 || ws.size()!=4 || ws[0]!=ws[1] || xs[1]!=ws[2] ||
            bs!=ov::Shape{1,1,1,ws[3]} || stride_<1 || stride_>128 || pad_<0 || pad_>128 ||
            (has_bias_!=0 && has_bias_!=1 && has_bias_!=4 && has_bias_!=8 && has_bias_!=33)) throw std::invalid_argument("Invalid projection signature");
        baoiad::Geometry d{int(xs[0]),int(xs[1]),int(xs[2]),int(xs[3]),
                           int(ws[0]),int(ws[3]),int(stride_),int(pad_),int(has_bias_)&~1};
        d.check();
        return d;
    }
public:
    OPENVINO_OP("FusedProjection","baoiad_projection_v1");
    FusedProjection()=default;
    FusedProjection(const ov::OutputVector& input,int64_t s,int64_t p,int64_t b)
       :Op(input),stride_(s),pad_(p),has_bias_(b) { constructor_validate_and_infer_types(); }
    bool visit_attributes(ov::AttributeVisitor& v) override {
        v.on_attribute("stride",stride_);
        v.on_attribute("pad",pad_);
        v.on_attribute("has_bias",has_bias_);
        return true;
    }
    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this,get_input_size()==3,"Expected data, weight and bias tensors");
        for (int i=0;i<3;++i)
            NODE_VALIDATION_CHECK(this,get_input_element_type(i)==ov::element::f32,"FP32 required");
        const auto d=dims();
        set_output_type(0,ov::element::f32,ov::Shape{size_t(d.n),size_t(d.o),size_t(d.oh()),size_t(d.ow())});
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& input) const override {
        return std::make_shared<FusedProjection>(input,stride_,pad_,has_bias_);
    }
    bool has_evaluate() const override {return true;}
    bool evaluate(ov::TensorVector& out,const ov::TensorVector& in) const override {
        if (in.size()!=3 || out.size()!=1) return false;
        for (int i=0;i<3;++i)
            if (!in[i].is_continuous() || in[i].get_shape()!=get_input_shape(i) ||
                in[i].get_element_type()!=ov::element::f32) return false;
        out[0].set_shape(get_output_shape(0));
        if (!out[0].is_continuous() || out[0].get_element_type()!=ov::element::f32) return false;
        baoiad::project(dims(),in[0].data<const float>(),in[1].data<const float>(),
                         (has_bias_&1)?in[2].data<const float>():nullptr,out[0].data<float>());
        return true;
    }
};
}
OPENVINO_CREATE_EXTENSIONS(std::vector<ov::Extension::Ptr>{std::make_shared<ov::OpExtension<FusedProjection>>()})
