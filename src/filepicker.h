#pragma once

#include <QObject>
#include <QString>
#include <functional>

// Abstract directory picker so tests can inject a fake without D-Bus portals.
class FilePicker : public QObject {
    Q_OBJECT
public:
    explicit FilePicker(QObject *parent = nullptr) : QObject(parent) {}
    ~FilePicker() override = default;

    virtual void pickDirectory(const QString &title,
                               const QString &startDir,
                               std::function<void(const QString &)> onPicked) = 0;
};
