{
  description = "Pinned Bainova source-extension package";
  inputs.bainova.url = "github:bainova-org/bainova/ca42c1761cc900cd823961e58d9c02ee9bf86133";
  outputs = { self, bainova }: {
    packages.x86_64-linux.default = bainova.packages.x86_64-linux.default.override {
      extensions = [ self ];
    };
  };
}
