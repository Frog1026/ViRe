import torch
import torchvision
from diffusers import AutoencoderKL, \
    StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
from PIL import Image

class SDXL():
    def __init__(self, ipadapter_type=''):
        torch.set_grad_enabled(False)
        vae = AutoencoderKL.from_pretrained(
            "../../vision_backbone/SDXL/sdxl-vae-fp16-fix",
            torch_dtype=torch.float16
        )
        # self.pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            "../../vision_backbone/SDXL/stable-diffusion-xl-base-1.0",
            vae=vae,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True
        ).to("cuda")
        self.pipe.load_ip_adapter(
            '../../vision_backbone/SDXL/IP-Adapter',
            subfolder="sdxl_models",
            weight_name=f"ip-adapter_sdxl{ipadapter_type}.safetensors"
        )
        self.pipe.set_progress_bar_config(disable=True)
        self.device = self.pipe.device
        # self.pipe.enable_model_cpu_offload()
        seeds = [0, 1, 2, 3, 4]
        self.generators = [torch.Generator(self.device).manual_seed(seed) for seed in seeds]

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    @torch.no_grad()
    def generate(self, eeg_z, image, return_grid=False):
        eeg_z = eeg_z.detach()
        image = image.resize((512, 512))

        size = 512

        # prompt = (
        #     "photograph, natural lighting, realistic, detailed, high resolution, 8k, "
        #     "sharp focus, professional photography, natural colors, authentic, "
        #     "lifelike, true to life, unedited, raw photo"
        # )
        #
        # negative_prompt = (
        #     "painting, drawing, artwork, illustration, cartoon, anime, "
        #     "digital art, concept art, stylized, artistic, "
        #     "low quality, worst quality, bad quality, blurry, pixelated, "
        #     "deformed, distorted, unrealistic lighting, "
        #     "low resolution, bad proportions, extra limbs, watermark, text, "
        #     "saturated, oversaturated, vignette, filter, photoshopped"
        # )

        prompt = "best quality, high quality, high resolution, detailed, 8k"
        negative_prompt = 'low quality, blurry, pixelated, cartoonish, deformed, distorted, unrealistic lighting, low resolution, bad proportions, extra limbs, watermark, text, monochrome, bad anatomy'

        # prompt = ""
        # negative_prompt = ""

        batch_size = len(self.generators)

        for index in range(eeg_z.shape[0]):
            z = eeg_z[index].unsqueeze(0).unsqueeze(0).detach()
            neg_z = torch.zeros_like(z).detach()

            batch_z = z.repeat(batch_size, 1, 1, 1)
            batch_neg_z = neg_z.repeat(batch_size, 1, 1, 1)

            # 单次调用生成5张图片
            results = self.pipe(
                prompt=[prompt] * batch_size,
                negative_prompt=[negative_prompt] * batch_size,
                ip_adapter_image_embeds=[torch.cat([batch_neg_z, batch_z], dim=0).to(torch.float16)],
                height=size,
                width=size,
                generator=self.generators,
                do_classifier_free_guidance=False,
                num_images_per_prompt=1,
                # num_inference_steps=1,
                output_type="pt",
            )

            combined = torch.zeros(3, size, size * (batch_size)).to(self.device)  # 先创建一个空的拼接张量

            x_offset = 0
            for img in results.images:
                combined[:, :, x_offset:x_offset + size] = img
                x_offset += size

            return combined, results.images.float()

    def __del__(self):
        # 清理时确保梯度状态正确
        torch.set_grad_enabled(True)


if __name__ == '__main__':
    x = torch.randn((1, 1280))
    img = Image.open('test.jpg').resize((512, 512))
    sdxl = SDXL()
    sdxl.generate(x, img)

