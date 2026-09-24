import torch

def load_dualpath_model(model, model_file):

    if isinstance(model_file, str):
        raw_state_dict = torch.load(model_file, map_location=torch.device('cpu'))

        if 'model' in raw_state_dict.keys():
            raw_state_dict = raw_state_dict['model']
    else:
        raw_state_dict = model_file

    state_dict = {}
    for k, v in raw_state_dict.items():
        if k.find('patch_embed') >= 0:
            state_dict[k] = v


        elif k.find('block') >= 0:
            state_dict[k] = v

        elif k.find('norm') >= 0:
            state_dict[k] = v


    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)
    del state_dict
