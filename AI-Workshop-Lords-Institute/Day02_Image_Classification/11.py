import cv2
import torch
import torchvision.transforms as transforms

# load the model
model = torch.load("best_model.pt", map_location=torch.device("cpu"), weights_only=False)
model.eval()

# class labels
class_labels = ['asim' , 'maaz' , 'shaoib' , 'unknown']

transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

# open webcam
capture = cv2.VideoCapture(0)   # change to 1 if you have external cam

while True:
    isTrue, frame = capture.read()
    if not isTrue:
        break

    # preprocess
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = transform(image)
    image = image.unsqueeze(0)

    # inference
    with torch.no_grad():
        output = model(image)
        _, predicted_class = output.max(1)
        predicted_class = predicted_class.item()

    # get label
    predicted_class_name = class_labels[predicted_class]

    # draw on frame
    cv2.putText(frame, predicted_class_name, (10,50),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 2)

    cv2.imshow('MyVideo', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()